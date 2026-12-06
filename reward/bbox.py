import math
import re
from typing import Any

from .utils import extract_boxed_content

NUMBER_RE = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
BBOX_IN_BRACKETS_RE = re.compile(
    rf"\[\s*{NUMBER_RE}(?:\s*,\s*{NUMBER_RE}){{3}}\s*\]"
)
BBOX_TAG_RE = re.compile(r"<box>(.*?)</box>", re.DOTALL | re.IGNORECASE)


def _numbers_to_bbox(text: str):
    nums = re.findall(NUMBER_RE, text)
    if len(nums) < 4:
        return None
    return [float(x) for x in nums[:4]]


def _normalize_bbox(raw_bbox):
    if raw_bbox is None or len(raw_bbox) != 4:
        return None
    if not all(math.isfinite(v) for v in raw_bbox):
        return None
    x1, y1, x2, y2 = raw_bbox
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _extract_bbox_from_value(value: Any):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return _extract_bbox_from_value(value[0])
        if len(value) == 4 and all(isinstance(v, (int, float)) for v in value):
            return [float(v) for v in value]
        if value and isinstance(value[0], (list, tuple)):
            return _extract_bbox_from_value(value[0])
        return None
    return extract_bbox(str(value))


def extract_bbox(text: str):
    for box_text in BBOX_TAG_RE.findall(text):
        bbox = _numbers_to_bbox(box_text)
        if bbox is not None:
            return bbox

    m = BBOX_IN_BRACKETS_RE.search(text)
    if m:
        return _numbers_to_bbox(m.group(0))

    bbox = _numbers_to_bbox(text)
    return bbox


def _last_answer_or_box_text(completions: str):
    answer_blocks = extract_boxed_content(completions)
    if answer_blocks:
        return answer_blocks[-1]

    box_blocks = BBOX_TAG_RE.findall(completions)
    if box_blocks:
        return box_blocks[-1]

    return completions


def _bbox_iou(predicted_bbox, gt_bbox):
    xA = max(predicted_bbox[0], gt_bbox[0])
    yA = max(predicted_bbox[1], gt_bbox[1])
    xB = min(predicted_bbox[2], gt_bbox[2])
    yB = min(predicted_bbox[3], gt_bbox[3])
    inter_area = max(0, xB - xA) * max(0, yB - yA)
    pred_area = (predicted_bbox[2] - predicted_bbox[0]) * (
        predicted_bbox[3] - predicted_bbox[1]
    )
    gt_area = (gt_bbox[2] - gt_bbox[0]) * (gt_bbox[3] - gt_bbox[1])
    denom = pred_area + gt_area - inter_area
    if denom <= 0:
        return 0.0
    return inter_area / float(denom)


def _bbox_center_reward(predicted_bbox, gt_bbox):
    pred_cx = (predicted_bbox[0] + predicted_bbox[2]) / 2.0
    pred_cy = (predicted_bbox[1] + predicted_bbox[3]) / 2.0
    gt_cx = (gt_bbox[0] + gt_bbox[2]) / 2.0
    gt_cy = (gt_bbox[1] + gt_bbox[3]) / 2.0
    coord_scale = max(1.0, *(abs(v) for v in predicted_bbox + gt_bbox))
    diag = math.sqrt(2.0) * coord_scale
    dist = math.hypot(pred_cx - gt_cx, pred_cy - gt_cy)
    return max(0.0, 1.0 - dist / diag)


def bbox_reward_components(completions: str, answer: Any):
    completion = _last_answer_or_box_text(completions)
    predicted_raw = extract_bbox(completion)
    gt_raw = _extract_bbox_from_value(answer)
    bbox_format_reward = float(predicted_raw is not None and len(predicted_raw) == 4)

    predicted_bbox = _normalize_bbox(predicted_raw)
    gt_bbox = _normalize_bbox(gt_raw)
    if predicted_bbox is None or gt_bbox is None:
        return {
            "bbox_iou_reward": 0.0,
            "bbox_center_reward": 0.0,
            "bbox_format_reward": bbox_format_reward,
        }

    return {
        "bbox_iou_reward": _bbox_iou(predicted_bbox, gt_bbox),
        "bbox_center_reward": _bbox_center_reward(predicted_bbox, gt_bbox),
        "bbox_format_reward": bbox_format_reward,
    }


def bbox_reward_fn(completions: str, answer: str):
    return bbox_reward_components(completions, answer)["bbox_iou_reward"]
