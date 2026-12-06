import asyncio
import ast
import os
import uuid
from numbers import Number
from typing import Any

import aiofiles
import aiofiles.os
import colorama
import numpy as np
import torch
from areal.api.cli_args import GenerationHyperparameters
from areal.api.io_struct import ModelRequest
from areal.utils import stats_tracker
from areal.utils.data import concat_padded_tensors
from areal.utils.image import image2base64
from areal.workflow.vision_rlvr import VisionRLVRWorkflow as BaseVisionRLVRWorkflow
from sglang.srt.sampling.dynamic_attention_boost import DynamicAttentionBoostProcessor
from transformers import AutoProcessor, PreTrainedTokenizerFast

from api.cli_args import AttentionBoostConfig

ATTENTION_BOOST_PROCESSOR = DynamicAttentionBoostProcessor.to_str()


class VisionRLVRWorkflow(BaseVisionRLVRWorkflow):
    def __init__(
        self,
        reward_fn,
        gconfig: GenerationHyperparameters,
        tokenizer: PreTrainedTokenizerFast,
        processor: AutoProcessor,
        enable_thinking: bool,
        rollout_stat_scope: str = "rollout",
        dump_dir: str | None = None,
        stat_by_type=False,
        attention_boost: AttentionBoostConfig | None = None,
    ):
        super().__init__(
            reward_fn,
            gconfig,
            tokenizer,
            processor,
            enable_thinking,
            rollout_stat_scope=rollout_stat_scope,
            dump_dir=dump_dir,
        )
        self.processor = processor
        self.stat_by_type = stat_by_type
        self.attention_boost = attention_boost or AttentionBoostConfig()

    @staticmethod
    def _numeric_reward_items(reward: dict[str, Any]):
        items = {}
        for key, value in reward.items():
            if isinstance(value, Number):
                items[key] = float(value)
        return items

    @staticmethod
    def _parse_bbox_value(raw_value: Any):
        if raw_value is None:
            return None
        if isinstance(raw_value, list):
            if len(raw_value) == 1:
                return VisionRLVRWorkflow._parse_bbox_value(raw_value[0])
            if len(raw_value) == 4 and all(
                isinstance(v, (int, float)) for v in raw_value
            ):
                return [float(v) for v in raw_value]
            if raw_value and isinstance(raw_value[0], list):
                return VisionRLVRWorkflow._parse_bbox_value(raw_value[0])
            return None
        if isinstance(raw_value, tuple):
            return VisionRLVRWorkflow._parse_bbox_value(list(raw_value))
        if isinstance(raw_value, str):
            try:
                return VisionRLVRWorkflow._parse_bbox_value(ast.literal_eval(raw_value))
            except (SyntaxError, ValueError):
                return None
        return None

    def _resolve_gt_bbox(self, data):
        for key in self.attention_boost.bbox_key_candidates:
            bbox = self._parse_bbox_value(data.get(key))
            if bbox is not None:
                return bbox

        answer_type = data.get(self.attention_boost.answer_type_key)
        if str(answer_type) != self.attention_boost.bbox_answer_type:
            return None
        return self._parse_bbox_value(data.get(self.attention_boost.answer_key))

    def _build_attention_boost(self, data):
        if not self.attention_boost.enabled:
            return None, {}
        if len(data["images"]) != 1:
            return None, {}

        image = data["images"][0]
        custom_params = {
            "boost_mode": self.attention_boost.boost_mode,
            "boost_factor": self.attention_boost.boost_factor,
            "image_size": [image.width, image.height],
            "bbox_check_interval": self.attention_boost.bbox_check_interval,
            "bbox_decode_window": self.attention_boost.bbox_decode_window,
            "use_relative_coords": self.attention_boost.use_relative_coords,
            "relative_scale": self.attention_boost.relative_scale,
        }
        if self.attention_boost.layers_to_modify is not None:
            custom_params["layers_to_modify"] = [
                int(v) for v in self.attention_boost.layers_to_modify[:2]
            ]
        elif (
            self.attention_boost.boost_layer_start != 0
            or self.attention_boost.boost_num_layers is not None
        ):
            layer_start = max(0, int(self.attention_boost.boost_layer_start))
            if self.attention_boost.boost_num_layers is None:
                layer_end = 10**9
            else:
                layer_end = layer_start + max(1, int(self.attention_boost.boost_num_layers))
            custom_params["layers_to_modify"] = [layer_start, layer_end]
        gt_bbox = self._resolve_gt_bbox(data)
        if gt_bbox is not None:
            custom_params["gt_bbox"] = gt_bbox
        elif self.attention_boost.generated_relative_scale is not None:
            custom_params["relative_scale"] = self.attention_boost.generated_relative_scale
        return ATTENTION_BOOST_PROCESSOR, custom_params

    async def arun_episode(self, engine, data):
        processed_input = self.processor(
            images=data["images"] if len(data["images"]) > 0 else None,
            text=data["messages"],
            padding=False,
            return_tensors="pt",
        )

        input_ids = processed_input["input_ids"].tolist()[0]
        prompt_mm_token_type_ids = None
        if "mm_token_type_ids" in processed_input:
            prompt_mm_token_type_ids = processed_input["mm_token_type_ids"].tolist()[0]

        n_samples = self.gconfig.n_samples

        if len(data["images"]) == 0:
            byte_images = None
        else:
            byte_images = image2base64(data["images"])
        custom_logit_processor, custom_params = self._build_attention_boost(data)

        req = ModelRequest(
            rid=uuid.uuid4().hex,
            input_ids=input_ids,
            image_data=byte_images,
            gconfig=self.gconfig.new(n_samples=1),
            tokenizer=self.tokenizer,
            processor=self.processor,
            custom_logit_processor=custom_logit_processor,
            custom_params=custom_params,
        )
        resps = await asyncio.gather(*[engine.agenerate(req) for _ in range(n_samples)])

        version = engine.get_version()
        prompt_strs = []
        completions_strs = []
        rewards = []
        seqlens = []

        results = []

        avg_acc_reward = 0.0
        for i, resp in enumerate(resps):
            seq = resp.input_tokens + resp.output_tokens
            logprobs = [0.0] * resp.input_len + resp.output_logprobs
            loss_mask = [0] * resp.input_len + [1] * resp.output_len
            versions = [-1] * resp.input_len + resp.output_versions

            prompt_str = self.tokenizer.decode(input_ids)
            completions_str = self.tokenizer.decode(resp.output_tokens)
            prompt_strs.append(prompt_str)
            completions_strs.append(completions_str)
            seqlens.append(len(seq))
            reward = await self.async_reward_fn(
                prompt=prompt_str,
                completions=completions_str,
                prompt_ids=resp.input_tokens,
                completion_ids=resp.output_tokens,
                **data,
            )

            if isinstance(reward, dict):
                # We expect the return data structure is:
                # {"reward": float, "acc_reward": float (optional), "format_reward": float (optional), ...}
                acc_reward = reward.get("acc_reward", 0.0)
                avg_acc_reward += acc_reward / n_samples
                reward_items = self._numeric_reward_items(reward)
                component_items = {
                    key: value for key, value in reward_items.items() if key != "reward"
                }
                if component_items:
                    stats_tracker.get(self.rollout_stat_scope).scalar(
                        **component_items
                    )
                    if self.stat_by_type and "problem_type" in data:
                        stats_tracker.get(self.rollout_stat_scope).scalar(
                            **{
                                f"{key}_{data['problem_type']}": value
                                for key, value in component_items.items()
                            }
                        )
                reward = float(reward["reward"])
            else:
                avg_acc_reward += reward / n_samples
                reward = float(reward)

            # Log reward.
            if self.stat_by_type and "problem_type" in data:
                stats_tracker.get(self.rollout_stat_scope).scalar(
                    **{f"reward_{data['problem_type']}": reward}
                )
            stats_tracker.get(self.rollout_stat_scope).scalar(reward=reward)

            rewards.append(reward)
            res = dict(
                # unsqueeze to add an additional batch dimension
                input_ids=torch.tensor(seq).unsqueeze(0),
                loss_mask=torch.tensor(loss_mask).unsqueeze(0),
                # We store multi_modal_input for each data point as a dict,
                logprobs=torch.tensor(logprobs).unsqueeze(0),
                versions=torch.tensor(versions).unsqueeze(0),
                attention_mask=torch.ones(len(seq), dtype=torch.bool).unsqueeze(0),
                # reward
                rewards=torch.tensor([reward]).float(),
            )
            if (
                prompt_mm_token_type_ids is not None
                and len(prompt_mm_token_type_ids) == resp.input_len
            ):
                mm_token_type_ids = prompt_mm_token_type_ids + [0] * resp.output_len
                res["mm_token_type_ids"] = torch.tensor(
                    mm_token_type_ids, dtype=torch.long
                ).unsqueeze(0)
            if "pixel_values" in processed_input:
                multi_modal_input = [
                    {
                        "pixel_values": processed_input["pixel_values"],
                    }
                ]
                res["multi_modal_input"] = multi_modal_input

            if "image_grid_thw" in processed_input:
                res["multi_modal_input"][0]["image_grid_thw"] = processed_input[
                    "image_grid_thw"
                ]
            if "second_per_grid_ts" in processed_input:
                res["multi_modal_input"][0]["second_per_grid_ts"] = processed_input[
                    "second_per_grid_ts"
                ]
            results.append(res)

        if rewards:
            reward_array = np.asarray(rewards, dtype=np.float32)
            reward_range = float(reward_array.max() - reward_array.min())
            reward_std = float(reward_array.std())
            reward_group_stats = {
                "reward_group_std": reward_std,
                "reward_group_range": reward_range,
                "reward_group_all_equal": float(reward_range <= 1e-6),
                "acc_reward_group_avg": float(avg_acc_reward),
            }
            stats_tracker.get(self.rollout_stat_scope).scalar(**reward_group_stats)
            if self.stat_by_type and "problem_type" in data:
                stats_tracker.get(self.rollout_stat_scope).scalar(
                    **{
                        f"{key}_{data['problem_type']}": value
                        for key, value in reward_group_stats.items()
                    }
                )

        if self.dump_dir is not None:
            dump_path = os.path.join(self.dump_dir, str(version))
            await aiofiles.os.makedirs(dump_path, exist_ok=True)
            # Get the unique identifier for this prompt
            qid = None
            for key in ["query_id", "id", "qid"]:
                qid = data.get(key, None)
                if qid is not None:
                    break
            qid = qid or uuid.uuid4().hex

            # Dump rollout to file
            file_path = os.path.join(dump_path, f"{qid}.txt")
            async with aiofiles.open(file_path, "a") as f:
                n_samples = self.gconfig.n_samples
                for i, (p, c, r, sl) in enumerate(
                    zip(prompt_strs, completions_strs, rewards, seqlens)
                ):
                    info = "\n".join(
                        [
                            f"idx: {i + 1} / {n_samples}, seqlen: {sl}, reward is {r}.",
                            f"prompt is \n{colorama.Fore.YELLOW + colorama.Style.DIM}{p}{colorama.Style.RESET_ALL}",
                            f"sequence is: \n{colorama.Fore.YELLOW + colorama.Style.DIM}{c}{colorama.Style.RESET_ALL}",
                        ]
                    )
                    await f.write(info + "\n")

        return concat_padded_tensors(results)
