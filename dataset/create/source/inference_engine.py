from ..dispatch_engine import AsyncDPDispathEngine
from ...prompt import NORMAL_PROMPT, THINKING_PROMPT


class AsyncDPDispathEngineForThink(AsyncDPDispathEngine):
    def _make_task(self, sample):
        if "prompt_type" in sample and sample["prompt_type"] == "normal":
            prompt = NORMAL_PROMPT
        else:
            prompt = THINKING_PROMPT

        sample.update(
            {
                "prompt": [
                    *[
                        {
                            "type": "image",
                            "image": image_pil,
                        }
                        for image_pil in sample["images"]
                    ],
                    {
                        "type": "text",
                        "text": prompt + "\n" + sample["problem"],
                    },
                ]
            }
        )

        return sample
