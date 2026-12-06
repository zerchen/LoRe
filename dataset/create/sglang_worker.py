import ray


@ray.remote(num_gpus=1)
class SGLangWorker:
    def __init__(self, model_name: str, engine: ray.actor.ActorHandle, dump_engine: ray.actor.ActorHandle, sampling_params: dict):
        self.model_name = model_name
        self.engine = engine
        self.dump_engine = dump_engine
        self.sampling_params = sampling_params

    def initialize(self):
        if self.sampling_params["n"] > 1:
            import sglang as sgl
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self.llm = sgl.Engine(
                model_path=self.model_name,
                trust_remote_code=True
            )
        else:
            self.llm = None

    def _request(self, req) -> list[str]:
        if self.sampling_params["n"] > 1:
            from qwen_vl_utils import process_vision_info

            prompt = req["prompt"]
            conv = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ]

            text = self.processor.apply_chat_template(
                conv,
                tokenize=False,
                add_generation_prompt=True
            )
            image_inputs, _ = process_vision_info(conv, image_patch_size=self.processor.image_processor.patch_size)

            outputs = self.llm.generate(text, sampling_params=self.sampling_params, image_data=image_inputs)
            if not isinstance(outputs, list):
                outputs = [outputs]
            return [o["text"] for o in outputs]
        else:
            return []

    def start(self):
        print(f"Worker {ray.get_runtime_context().get_node_id()} starting processing loop.")
        while True:
            req = ray.get(self.engine.fetch_task.remote())
            if req is None:
                print("No more tasks received, stopping worker.")
                # no more tasks
                break

            result = self._request(req)
            req["result"] = result
            if ray.get(self.dump_engine.submit_result.remote(req)):
                break
