import re
from math import *

from .utils import extract_boxed_content

BBOX_TAG_RE = re.compile(
    r"<box>\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*</box>",
    re.DOTALL | re.IGNORECASE,
)
BBOX_LIST_RE = re.compile(
    r"\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\]"
)


# endregion
def format_reward_fn(completion, **kwargs):
    if completion.count("<answer>") != 1 or completion.count("</answer>") != 1:
        return 0.0

    answers = extract_boxed_content(completion)
    if len(answers) != 1 or answers[0].strip() == "":
        return 0.0

    think_starts = completion.count("<think>")
    think_ends = completion.count("</think>")
    if think_starts != think_ends:
        return 0.0
    if think_starts > 1:
        return 0.0

    return 1.0

def must_have_bbox_reward_fn(completion, **kwargs):
    if BBOX_TAG_RE.search(completion):
        return 1.0

    think_blocks = re.findall(r"<think>(.*?)</think>", completion, re.DOTALL)
    for block in think_blocks:
        if BBOX_LIST_RE.search(block):
            return 1.0

    return 0.0
