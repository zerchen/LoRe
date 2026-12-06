from dataclasses import dataclass, field
from typing import List

from areal.api.cli_args import DatasetConfig as BaseDatasetConfig
from areal.api.cli_args import GRPOConfig as BaseGRPOConfig
from areal.api.cli_args import PPOActorConfig as BasePPOActorConfig


@dataclass
class DatasetConfig(BaseDatasetConfig):
    split: str = field(
        default="train",
        metadata={"help": "Dataset split to use (e.g., 'train', 'valid', 'test')"},
    )
    ignore_prompt_type: bool = field(
        default=False,
        metadata={"help": "Whether to ignore prompt type"},
    )

@dataclass
class PPOActorConfig(BasePPOActorConfig):
    importance_sampling_level: str = field(
        default="token",
        metadata={
            "help": "Level at which to compute importance sampling ratios. 'token': per-token ratios (standard PPO). 'sequence': sequence-level geometric mean of per-token ratios (GSPO).",
            "choices": ["token", "sequence"],
        },
    )


@dataclass
class AttentionBoostConfig:
    enabled: bool = field(
        default=False,
        metadata={"help": "Enable sglang dynamic attention boost during rollout."},
    )
    boost_mode: str = field(
        default="cache_values",
        metadata={
            "help": "Attention boost mode.",
            "choices": ["eager_bias", "cache_values", "cache_kv"],
        },
    )
    boost_factor: float = field(
        default=2.0,
        metadata={"help": "Scaling factor applied by the attention boost processor."},
    )
    use_relative_coords: bool = field(
        default=True,
        metadata={"help": "Interpret bbox coordinates as relative image coordinates."},
    )
    relative_scale: float = field(
        default=1.0,
        metadata={"help": "Coordinate scale used when converting relative bbox values."},
    )
    bbox_key_candidates: List[str] = field(
        default_factory=lambda: ["gt_bbox", "bbox"],
        metadata={"help": "Sample keys checked for bbox annotations before falling back to answers."},
    )
    answer_key: str = field(
        default="answer",
        metadata={"help": "Sample key used to derive bbox labels for grounding data."},
    )
    answer_type_key: str = field(
        default="answer_type",
        metadata={"help": "Sample key that identifies bbox-style supervision."},
    )
    bbox_answer_type: str = field(
        default="bbox",
        metadata={"help": "Answer type value that marks bbox-supervised samples."},
    )
    bbox_check_interval: int = field(
        default=4,
        metadata={"help": "Decode polling interval when inferring bbox from generated text."},
    )
    bbox_decode_window: int = field(
        default=128,
        metadata={"help": "Number of recent tokens used to search for <box> tags."},
    )
    boost_layer_start: int = field(
        default=0,
        metadata={"help": "First decoder layer to apply attention boost to."},
    )
    boost_num_layers: int | None = field(
        default=None,
        metadata={"help": "Number of decoder layers to boost. None means all layers from boost_layer_start."},
    )
    layers_to_modify: List[int] | None = field(
        default=None,
        metadata={"help": "Explicit [start, end) decoder layer range for attention boost."},
    )
    generated_relative_scale: float | None = field(
        default=None,
        metadata={"help": "Coordinate scale for generated boxes. Defaults to relative_scale."},
    )


@dataclass
class GRPOConfig(BaseGRPOConfig):
    actor: PPOActorConfig = field(
        default_factory=PPOActorConfig,
    )
    attention_boost: AttentionBoostConfig = field(
        default_factory=AttentionBoostConfig,
    )
    train_dataset: DatasetConfig = field(default_factory=DatasetConfig)
    valid_dataset: DatasetConfig | None = field(default=None)
