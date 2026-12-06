<h1 align="center">LoRe</h1>

<h3 align="center">Look Before You Reason: Implicit Visual Thinking for Efficient Multimodal Reasoning</h3>

<p align="center">
  <a href="https://zerchen.github.io/">Zerui Chen</a> ·
  <a href="https://www.geoch.top/">Changrui Chen</a> ·
  <a href="https://fei-ni.github.io/">Fei Ni</a> ·
  <a href="https://jiankangdeng.github.io/">Jiankang Deng</a><br>
  MVP Lab, Imperial College London<br>
  <strong>NeurIPS 2026</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.27341">Paper</a> ·
  <a href="https://zerchen.github.io/projects/lore.html">Project page</a> ·
  <a href="#citation">Citation</a>
</p>

LoRe lets a vision-language model focus on a region of an image while answering a question. The model emits a bounding box, maps it to visual tokens, and scales the corresponding values in its KV cache. Decoding then continues in the same turn.

![LoRe detects a region, scales its visual-token values, and trains the policy with GRPO.](assets/method.png)

This repository contains the GRPO training code, the modified AReaL and SGLang implementations, and recipes for Qwen2.5-VL-7B and Qwen3-VL-8B. **No model checkpoints are included.** Each recipe starts from a public Qwen Instruct model.

## 🛠️ Environment setup

The reference runs used Linux x86-64, Python 3.12.11, CUDA 12.8, and eight NVIDIA H200 GPUs on one node. Four GPUs serve SGLang rollouts and four run FSDP. Install on a host with a CUDA-compatible driver, the CUDA build toolchain, a C++ compiler, the Cairo system library, and [uv](https://docs.astral.sh/uv/getting-started/installation/).

| Training recipe | Installer argument | Transformers | Base model |
| --- | --- | --- | --- |
| Qwen2.5-VL-7B | `qwen25` | 4.56.1 | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |
| Qwen3-VL-8B | `qwen3` | 5.6.2 | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |

From a fresh checkout, select the recipe you intend to train. Both use PyTorch 2.9.1, torchvision 0.24.1, cuDNN 9.16.0.29, FlashInfer 0.6.2 and Ray 2.55.0. The installer builds the bundled AReaL 0.3.4 and SGLang 0.5.2 code with the LoRe rollout changes.

```bash
git clone https://github.com/zerchen/LoRe.git
cd LoRe
uv venv --python 3.12.11 .venv
source .venv/bin/activate
bash install.sh qwen25   # use qwen3 for Qwen3-VL-8B
```

Download the matching base model into the path used by the training configuration.

```bash
MODEL=Qwen2.5-VL-7B-Instruct   # or Qwen3-VL-8B-Instruct
hf download "Qwen/$MODEL" --local-dir "pretrained/$MODEL"
```

## 📦 Training data

Both runs used the six prepared subsets in the public `stage1-normal` release. Download the Parquet shards once and point the configs' `data/train` directory at them. [Training data on Hugging Face](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-1.5-RL-Data/tree/main/stage1-normal)

```bash
hf download mvp-lab/LLaVA-OneVision-1.5-RL-Data --repo-type dataset \
  --include 'stage1-normal/*/*.parquet' --local-dir data
ln -s stage1-normal data/train
```

| Subset directory | Task | Share of rows used |
| --- | --- | ---: |
| `refl4` | Ref-L4 grounding | 100% |
| `virgorlsa` | ViGoRL visual search | 100% |
| `sat2` | SAT-2 spatial reasoning | 100% |
| `pixmo_count` | PixMo counting | 50% |
| `infographicvqa` | InfographicVQA OCR | 25% |
| `ai2d` | AI2D diagram questions | 100% |

The configs apply the percentages after loading. If you already keep prepared shards under `data/train/<subset>/`, you can use that layout directly.

To convert a raw source yourself, run its adapter in a separate output directory. For example, this builds 200 AI2D examples on CPU. The downloaded shards above are the input for the reference recipes.

```bash
python -m dataset.create --dataset-name ai2d --to-parquet-only \
  --dataset-size 200 --num-workers 2 --output-dir data/converted
```

## 🚀 Training

Run the command matching your installed recipe from the repository root.

```bash
# Qwen2.5-VL-7B
python -m areal.launcher.local trains/grpo.py \
  --config configs/qwen2.5vl-7b_grpo.yaml trial_name=qwen25-lore

# Qwen3-VL-8B
python -m areal.launcher.local trains/grpo.py \
  --config configs/qwen3vl-8b_grpo.yaml trial_name=qwen3-lore
```

For Slurm, create the output directory before submitting the matching script. Adjust the resource directives for your cluster.

```bash
mkdir -p outputs/output_logs
sbatch scripts/qwen2.5vl-7b_train_grpo.sh   # Qwen2.5-VL
# sbatch scripts/qwen3vl-8b_train_grpo.sh   # Qwen3-VL
```

Both recipes use bfloat16, a batch of 32 prompts, 16 rollouts per prompt, a 4,096-token response limit and a value-cache multiplier of 2. The saver writes a Hugging Face checkpoint every 250 steps under `experiments/checkpoints/<user>/LoRe-RL/<trial_name>/default/`. Training logs go to `experiments/logs/<user>/LoRe-RL/<trial_name>/`.

## Citation

```bibtex
@inproceedings{chen2026lore,
  title     = {Look Before You Reason: Implicit Visual Thinking for Efficient Multimodal Reasoning},
  author    = {Chen, Zerui and Chen, Changrui and Ni, Fei and Deng, Jiankang},
  booktitle = {NeurIPS},
  year      = {2026}
}
```

## 🙏 Acknowledgements

The training and data pipelines build on LLaVA-OneVision-1.5-RL. AReaL provides the distributed training backend, and the modified SGLang runtime implements the cache updates during rollout. We thank the upstream authors and the Qwen team. [LLaVA-OneVision-1.5-RL](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-1.5-RL) · [AReaL](https://github.com/inclusionAI/AReaL) · [SGLang](https://github.com/sgl-project/sglang)

LoRe code is distributed under the [Apache License 2.0](LICENSE). Vendored components retain their upstream license notices.
