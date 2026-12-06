from .const import ProblemType

BOUNDING_BOX_PROMPT = (
    "Before your final answer, locate the most relevant region in the image and "
    "output its bounding box as <box>x1, y1, x2, y2</box>, where coordinates are "
    "in relative scale [0, 1000] with (x1, y1) as the top-left corner and "
    "(x2, y2) as the bottom-right corner. "
)

THINKING_PROMPT = (
    "Think and solve the following question step by step. "
    "Please put your thinking and analysis procedure within <think></think>. "
    f"{BOUNDING_BOX_PROMPT}"
    "Put ONLY your final answer within <answer></answer>."
)

NORMAL_PROMPT = (
    f"{BOUNDING_BOX_PROMPT}"
    "Put ONLY your final answer within <answer></answer>."
)

PROBLEM_TYPE_SPECIAL_PROMPT = {
    str(ProblemType.SPATIAL_REASONING): (
        "If multiple objects are relevant, first identify the key object or region that "
        "supports your answer and use its bounding box.\n"
    )
}
