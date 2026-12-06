"""Utilities for mapping image regions to visual token spans."""

from __future__ import annotations

import math
import re
from typing import List, Optional, Tuple, Union

import numpy as np
import torch


def bbox_to_visual_token_indices(
    bbox: Union[List[float], Tuple[float, ...], np.ndarray],
    original_img_size: Tuple[int, int],
    image_grid_thw: Union[torch.Tensor, List, Tuple, np.ndarray],
    actual_num_tokens: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Map an xyxy box in pixel coordinates to flattened visual token indices."""
    x1, y1, x2, y2 = bbox[:4]
    if x2 <= x1 or y2 <= y1:
        return None

    grid_h, grid_w = _parse_grid_thw(image_grid_thw)
    if actual_num_tokens is not None:
        grid_h, grid_w = _adjust_for_token_merging(grid_h, grid_w, actual_num_tokens)

    img_w, img_h = original_img_size
    gx1 = max(0, int(math.floor(x1 / img_w * grid_w)))
    gy1 = max(0, int(math.floor(y1 / img_h * grid_h)))
    gx2 = min(grid_w, int(math.ceil(x2 / img_w * grid_w)))
    gy2 = min(grid_h, int(math.ceil(y2 / img_h * grid_h)))

    if gx2 <= gx1 or gy2 <= gy1:
        return None

    rows, cols = np.meshgrid(
        np.arange(gy1, gy2), np.arange(gx1, gx2), indexing="ij"
    )
    return (rows.flatten() * grid_w + cols.flatten()).astype(np.int64)


def extract_bbox_from_text(text: str) -> Optional[List[float]]:
    """Extract the last ``<box>x1,y1,x2,y2</box>`` pattern from text."""
    pattern = r"<box>\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*</box>"
    matches = re.findall(pattern, text)
    if not matches:
        return None
    last = matches[-1]
    return [float(last[0]), float(last[1]), float(last[2]), float(last[3])]


def convert_relative_to_absolute(
    bbox: List[float],
    image_size: Tuple[int, int],
    scale: float = 1000.0,
) -> List[float]:
    """Convert relative bbox coordinates to absolute pixel coordinates."""
    width, height = image_size
    return [
        bbox[0] / scale * width,
        bbox[1] / scale * height,
        bbox[2] / scale * width,
        bbox[3] / scale * height,
    ]


def _parse_grid_thw(
    image_grid_thw: Union[torch.Tensor, List, Tuple, np.ndarray],
) -> Tuple[int, int]:
    if isinstance(image_grid_thw, torch.Tensor):
        image_grid_thw = image_grid_thw.cpu().numpy()
    if isinstance(image_grid_thw, np.ndarray) and image_grid_thw.ndim == 2:
        image_grid_thw = image_grid_thw[0]
    return int(image_grid_thw[1]), int(image_grid_thw[2])


def _adjust_for_token_merging(
    logical_h: int, logical_w: int, actual_num_tokens: int
) -> Tuple[int, int]:
    expected = logical_h * logical_w
    if actual_num_tokens == expected:
        return logical_h, logical_w

    ratio = expected / actual_num_tokens
    factor = (
        2
        if abs(ratio - 4.0) < 0.5
        else (4 if abs(ratio - 16.0) < 0.5 else int(math.sqrt(ratio) + 0.5))
    )

    grid_h, grid_w = logical_h // factor, logical_w // factor
    if grid_h * grid_w != actual_num_tokens:
        aspect = logical_h / logical_w
        grid_w = int(math.sqrt(actual_num_tokens / aspect) + 0.5)
        grid_h = actual_num_tokens // grid_w

    return grid_h, grid_w
