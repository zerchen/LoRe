from areal.utils import logging

from dataset.const import AnswerType, ProblemType

from .bbox import bbox_reward_components, bbox_reward_fn
from .bool import bool_reward_fn
from .critic import critic_reward_fn
from .format import format_reward_fn, must_have_bbox_reward_fn
from .generalcode import general_code_reward_fn
from .htmlcode import html_reward_fn
from .math import math_reward_fn
from .multiple_choice import multiplechoice_reward_fn
from .number import number_reward_fn
from .ocr import ocr_reward_fn
from .string_matching import string_matching_reward_fn
from .svgcode import svg_reward_fn

logger = logging.getLogger("Reward System")


REWARD_FUNCTION_MAPPING = {
    AnswerType.NUMBER: number_reward_fn,
    AnswerType.MATH_EXPRESSIONS: math_reward_fn,
    AnswerType.HTML_CODE: html_reward_fn,
    AnswerType.SVG_CODE: svg_reward_fn,
    AnswerType.BOOLEAN: bool_reward_fn,
    AnswerType.MULTIPLE_CHOICE: multiplechoice_reward_fn,
    AnswerType.OCRTEXT: ocr_reward_fn,
    AnswerType.GENERAL_CODE: general_code_reward_fn,
    AnswerType.BBOX: bbox_reward_fn,
    AnswerType.CRITIC: critic_reward_fn,
    AnswerType.ANY: string_matching_reward_fn,
}



class RewardSystem:
    def __init__(self):
        pass

    @staticmethod
    def _matches_enum(value, enum_value):
        return str(value) == str(enum_value)

    @staticmethod
    def _with_bonus(score: float, bonus: float):
        score = float(score)
        bonus = max(0.0, float(bonus))
        return min(1.0, score + (1.0 - score) * bonus)

    def reward(
        self,
        prompt: str,
        completions: str,
        answer: str | list[str],
        answer_type: AnswerType = None,
        *args,
        **kwargs
    ):
        if isinstance(answer, list) and len(answer) == 1:
            answer = answer[0]

        logger.debug(f"========================\nPrompt: {prompt}\n----------------------\nCompletions: {completions}\n---------------------\nAnswers: {answer}")

        if answer_type not in REWARD_FUNCTION_MAPPING:
            logger.warning(f"Unknown answer type: {answer_type}. Using string matching reward as default.")

        reward_fn = REWARD_FUNCTION_MAPPING.get(answer_type, string_matching_reward_fn)
        scores = reward_fn(completions, answer)

        rewards = {
            "acc_reward": scores,
        }

        shaping_bonus = 0.0
        answer_format_reward = format_reward_fn(completions)
        shaping_bonus += 0.03 * answer_format_reward
        rewards["answer_format_reward"] = answer_format_reward

        is_bbox_answer = self._matches_enum(answer_type, AnswerType.BBOX)
        if is_bbox_answer:
            bbox_rewards = bbox_reward_components(completions, answer)
            rewards.update(bbox_rewards)
            shaping_bonus += 0.05 * bbox_rewards["bbox_format_reward"]
            shaping_bonus += 0.15 * bbox_rewards["bbox_center_reward"]

        problem_type = kwargs.get("problem_type")
        needs_visual_grounding = problem_type is not None and any(
            self._matches_enum(problem_type, visual_type)
            for visual_type in (
                ProblemType.GROUNDING,
                ProblemType.SPATIAL_REASONING,
                ProblemType.EMBODIED,
            )
        )
        if needs_visual_grounding:
            bbox_presence_reward = must_have_bbox_reward_fn(completions)
            rewards["bbox_presence_reward"] = bbox_presence_reward
            shaping_bonus += 0.10 * bbox_presence_reward

        if shaping_bonus > 0.0:
            scores = self._with_bonus(scores, shaping_bonus)
        rewards["shaping_bonus"] = shaping_bonus
        
        rewards["reward"] = scores

        logger.debug(f"Reward Scores: {rewards}")
        return rewards
