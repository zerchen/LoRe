"""Dynamic attention boost helpers for multimodal generation."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from sglang.srt.sampling.attention_boost_utils import (
    bbox_to_visual_token_indices,
    convert_relative_to_absolute,
    extract_bbox_from_text,
)
from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

BOOST_MODE_EAGER_BIAS = "eager_bias"
BOOST_MODE_CACHE_VALUES = "cache_values"
BOOST_MODE_CACHE_KV = "cache_kv"
SUPPORTED_BOOST_MODES = {
    BOOST_MODE_EAGER_BIAS,
    BOOST_MODE_CACHE_VALUES,
    BOOST_MODE_CACHE_KV,
}


class DynamicAttentionBoostProcessor(CustomLogitProcessor):
    """Detect a generated bbox and activate the requested attention boost mode."""

    def __call__(
        self,
        logits: torch.Tensor,
        custom_param_list: Optional[List[Dict[str, Any]]] = None,
    ) -> torch.Tensor:
        if not custom_param_list:
            return logits

        for batch_idx, params in enumerate(custom_param_list):
            if not params:
                continue
            try:
                self._process_request(params)
            except Exception as exc:
                logger.warning(
                    "DynamicAttentionBoostProcessor failed for request %s: %s",
                    batch_idx,
                    exc,
                )
        return logits

    def _process_request(self, params: Dict[str, Any]) -> None:
        if params.get("__attention_boosted__"):
            return

        req = params.get("__req__")
        if req is None:
            return

        bbox = params.get("gt_bbox")
        if bbox is None:
            generated_len = len(req.output_ids)
            if generated_len < 10:
                return

            check_interval = max(1, int(params.get("bbox_check_interval", 4)))
            last_checked = int(params.get("__attention_boost_last_checked__", 0))
            if generated_len - last_checked < check_interval:
                return
            params["__attention_boost_last_checked__"] = generated_len

            if req.tokenizer is None:
                return

            decode_window = params.get("bbox_decode_window", 128)
            decode_window = int(decode_window) if decode_window else None
            decode_ids = (
                req.output_ids[-decode_window:]
                if decode_window is not None
                else req.output_ids
            )
            generated_text = req.tokenizer.decode(
                decode_ids,
                skip_special_tokens=True,
            )
            bbox = extract_bbox_from_text(generated_text)
            if bbox is None:
                return

        image_size = _resolve_image_size(req, params)
        if image_size is None:
            logger.warning("attention boost requires image_size metadata")
            return

        if params.get("use_relative_coords", False):
            scale = float(params.get("relative_scale", 1000.0))
            bbox = convert_relative_to_absolute(list(bbox), image_size, scale)
        else:
            bbox = list(bbox)

        absolute_positions = _extract_absolute_visual_positions(req, bbox, image_size)
        if not absolute_positions:
            return

        boost_mode = _normalize_boost_mode(params.get("boost_mode"))
        boost_factor = float(params.get("boost_factor", 2.0))
        if boost_factor <= 0:
            logger.warning("invalid boost_factor=%s", boost_factor)
            return

        params["__attention_boost_bbox__"] = bbox
        params["__attention_boost_positions__"] = absolute_positions
        params["__attention_boost_mode__"] = boost_mode
        params["__attention_boosted__"] = True

        if boost_mode in {BOOST_MODE_CACHE_VALUES, BOOST_MODE_CACHE_KV}:
            _apply_cache_boost(req, params, absolute_positions, boost_factor, boost_mode)


def maybe_apply_eager_attention_boost_to_decode_output(
    attn_output: torch.Tensor,
    q: torch.Tensor,
    layer: "RadixAttention",
    forward_batch: "ForwardBatch",
) -> torch.Tensor:
    """Override selected decode rows with exact eager-bias attention."""
    sampling_info = getattr(forward_batch, "sampling_info", None)
    custom_params = getattr(sampling_info, "custom_params", None)
    if not custom_params:
        return attn_output

    try:
        k_cache = forward_batch.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_cache = forward_batch.token_to_kv_pool.get_value_buffer(layer.layer_id)
    except Exception:
        return attn_output

    if k_cache.ndim != 3 or v_cache.ndim != 3:
        return attn_output
    if layer.tp_k_head_num <= 0 or layer.tp_q_head_num % layer.tp_k_head_num != 0:
        return attn_output

    attn_output_heads = attn_output.view(-1, layer.tp_q_head_num, layer.v_head_dim)
    q_heads = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
    req_to_token = forward_batch.req_to_token_pool.req_to_token
    kv_group_size = layer.tp_q_head_num // layer.tp_k_head_num

    for batch_idx, params in enumerate(custom_params):
        if not _should_apply_eager_bias(params, layer.layer_id):
            continue

        boost_factor = float(params.get("boost_factor", 2.0))
        if boost_factor <= 0:
            continue

        seq_len = int(forward_batch.seq_lens[batch_idx].item())
        positions = _get_valid_boost_positions(
            params.get("__attention_boost_positions__"),
            seq_len,
        )
        if not positions:
            continue

        req_pool_idx = int(forward_batch.req_pool_indices[batch_idx].item())
        physical_indices = req_to_token[req_pool_idx, :seq_len].long()
        keys = k_cache[physical_indices].transpose(0, 1).float()
        values = v_cache[physical_indices].transpose(0, 1).float()

        if kv_group_size > 1:
            keys = keys.repeat_interleave(kv_group_size, dim=0)
            values = values.repeat_interleave(kv_group_size, dim=0)

        boosted, _probs = _compute_eager_bias_output_and_probs(
            q_heads=q_heads[batch_idx].float(),
            keys=keys,
            values=values,
            positions=positions,
            boost_factor=boost_factor,
            scaling=layer.scaling,
            logit_cap=layer.logit_cap,
        )
        attn_output_heads[batch_idx].copy_(boosted.to(attn_output_heads.dtype))

    return attn_output


def _compute_eager_bias_output_and_probs(
    q_heads: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    positions: Sequence[int],
    boost_factor: float,
    scaling: float,
    logit_cap: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    scores = torch.einsum("hd,hnd->hn", q_heads, keys)
    scores.mul_(scaling)
    if logit_cap > 0:
        scores = logit_cap * torch.tanh(scores / logit_cap)

    bias = torch.zeros(scores.shape[-1], dtype=scores.dtype, device=scores.device)
    if positions:
        bias[torch.tensor(positions, dtype=torch.long, device=scores.device)] = math.log(
            boost_factor
        )
    scores = scores + bias.unsqueeze(0)

    probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
    output = torch.einsum("hn,hnd->hd", probs, values)
    return output, probs


def _apply_cache_boost(
    req: "Req",
    params: Dict[str, Any],
    absolute_positions: Sequence[int],
    boost_factor: float,
    boost_mode: str,
) -> None:
    kv_cache = params.get("__token_to_kv_pool__")
    req_to_token_pool = params.get("__req_to_token_pool__")
    if kv_cache is None or req_to_token_pool is None or req.req_pool_idx is None:
        logger.warning("attention boost requires KV cache references")
        return

    physical_indices = req_to_token_pool.req_to_token[
        req.req_pool_idx,
        torch.tensor(
            absolute_positions,
            dtype=torch.long,
            device=req_to_token_pool.req_to_token.device,
        ),
    ].long()

    layer_ids = _get_mha_layer_ids(kv_cache)
    if layer_ids is None:
        logger.warning(
            "unsupported KV cache type for attention boost: %s",
            type(kv_cache).__name__,
        )
        return

    layer_ids = _filter_layer_ids(layer_ids, params.get("layers_to_modify"))
    if not layer_ids:
        return

    for layer_id in layer_ids:
        _scale_rows_inplace(
            kv_cache.get_value_buffer(layer_id), physical_indices, boost_factor
        )
        if boost_mode == BOOST_MODE_CACHE_KV:
            _scale_rows_inplace(
                kv_cache.get_key_buffer(layer_id), physical_indices, boost_factor
            )


def _extract_absolute_visual_positions(
    req: "Req",
    bbox: List[float],
    image_size: Tuple[int, int],
) -> List[int]:
    if req.multimodal_inputs is None:
        return []

    image_item = None
    for item in req.multimodal_inputs.mm_items:
        if item.is_image() or item.is_video():
            image_item = item
            break
    if image_item is None or not image_item.offsets:
        return []

    grid_thw = image_item.model_specific_data.get("image_grid_thw")
    if grid_thw is None:
        grid_thw = image_item.model_specific_data.get("video_grid_thw")
    if grid_thw is None:
        return []

    visual_start, visual_end = image_item.offsets[0]
    num_visual_tokens = visual_end - visual_start + 1
    token_indices = bbox_to_visual_token_indices(
        bbox,
        image_size,
        grid_thw,
        actual_num_tokens=num_visual_tokens,
    )
    if token_indices is None or len(token_indices) == 0:
        return []

    seq_len = req.seqlen
    positions = token_indices + visual_start
    return sorted(
        {
            int(pos)
            for pos in positions.tolist()
            if 0 <= int(pos) < seq_len
        }
    )


def _resolve_image_size(
    req: "Req", params: Dict[str, Any]
) -> Optional[Tuple[int, int]]:
    image_size = params.get("image_size")
    if image_size is not None:
        return int(image_size[0]), int(image_size[1])

    if req.multimodal_inputs is None:
        return None

    for item in req.multimodal_inputs.mm_items:
        image_sizes = item.model_specific_data.get("image_sizes")
        if image_sizes:
            first = image_sizes[0]
            return int(first[0]), int(first[1])
    return None


def _normalize_boost_mode(mode: Optional[str]) -> str:
    mode = mode or BOOST_MODE_CACHE_VALUES
    if mode not in SUPPORTED_BOOST_MODES:
        raise ValueError(
            f"Unsupported boost_mode={mode!r}. Expected one of {sorted(SUPPORTED_BOOST_MODES)}"
        )
    return mode


def _scale_rows_inplace(tensor: torch.Tensor, row_indices: torch.Tensor, factor: float) -> None:
    if row_indices.numel() == 0:
        return
    tensor[row_indices] = tensor[row_indices] * factor


def _get_mha_layer_ids(kv_cache: Any) -> Optional[List[int]]:
    from sglang.srt.mem_cache.memory_pool import (
        HybridLinearKVPool,
        MHATokenToKVPool,
        MHATokenToKVPoolFP4,
        MLATokenToKVPool,
    )

    if isinstance(kv_cache, MHATokenToKVPoolFP4):
        return None
    if isinstance(kv_cache, MLATokenToKVPool):
        return None
    if isinstance(kv_cache, MHATokenToKVPool):
        return list(range(kv_cache.start_layer, kv_cache.start_layer + kv_cache.layer_num))
    if isinstance(kv_cache, HybridLinearKVPool):
        if getattr(kv_cache, "use_mla", False):
            return None
        return sorted(kv_cache.full_attention_layer_id_mapping.keys())
    return None


def _filter_layer_ids(
    layer_ids: Iterable[int], layers_to_modify: Optional[Sequence[int]]
) -> List[int]:
    if layers_to_modify is None or len(layers_to_modify) != 2:
        return list(layer_ids)
    start, end = int(layers_to_modify[0]), int(layers_to_modify[1])
    return [layer_id for layer_id in layer_ids if start <= layer_id < end]


def _should_apply_eager_bias(params: Optional[Dict[str, Any]], layer_id: int) -> bool:
    if not params or not params.get("__attention_boosted__"):
        return False
    if params.get("__attention_boost_mode__") != BOOST_MODE_EAGER_BIAS:
        return False
    if not params.get("__attention_boost_positions__"):
        return False
    return layer_id in _filter_layer_ids([layer_id], params.get("layers_to_modify"))


def _get_valid_boost_positions(
    positions: Optional[Sequence[int]], seq_len: int
) -> List[int]:
    if not positions:
        return []
    return sorted({int(pos) for pos in positions if 0 <= int(pos) < seq_len})
