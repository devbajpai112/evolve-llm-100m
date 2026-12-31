"""Central configuration for the Evolve-LLM project."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, Optional

import torch


def default_device() -> str:
    """Auto-detect the best available compute device."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class ModelConfig:
    """Architecture hyperparameters for CustomLLM (Decoder-only GQA + RoPE + SwiGLU)."""

    name: str = "evolve_100m"
    vocab_size: int = 16384
    embed_dim: int = 768
    num_layers: int = 14
    num_heads: int = 12
    num_kv_heads: int = 4
    ffn_dim: int = 2048
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_word_embeddings: bool = True
    use_qk_norm: bool = False
    nope_every: int = 0

    def __post_init__(self) -> None:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_heads

    @property
    def kv_groups(self) -> int:
        return self.num_heads // self.num_kv_heads

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "ModelConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


MODEL_PRESETS: Dict[str, ModelConfig] = {
    "evolve_v2_214m": ModelConfig(
        name="evolve_v2_214m",
        vocab_size=32768,
        embed_dim=768,
        num_layers=30,
        num_heads=12,
        num_kv_heads=4,
        ffn_dim=2048,
        max_seq_len=2048,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        dropout=0.0,
        tie_word_embeddings=True,
        use_qk_norm=True,
        nope_every=4,
    ),
    "evolve_100m": ModelConfig(
        name="evolve_100m",
        vocab_size=16384,
        embed_dim=768,
        num_layers=14,
        num_heads=12,
        num_kv_heads=4,
        ffn_dim=2048,
        max_seq_len=1024,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        dropout=0.0,
        tie_word_embeddings=True,
    ),
    "tiny_10m": ModelConfig(
        name="tiny_10m",
        vocab_size=16384,
        embed_dim=256,
        num_layers=6,
        num_heads=8,
        num_kv_heads=2,
        ffn_dim=768,
        max_seq_len=512,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        dropout=0.0,
        tie_word_embeddings=True,
    ),
    "full_3b": ModelConfig(
        name="full_3b",
        vocab_size=32000,
        embed_dim=2560,
        num_layers=26,
        num_heads=20,
        num_kv_heads=4,
        ffn_dim=6912,
        max_seq_len=4096,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        dropout=0.0,
        tie_word_embeddings=True,
    ),
    "full_7b": ModelConfig(
        name="full_7b",
        vocab_size=32000,
        embed_dim=4096,
        num_layers=32,
        num_heads=32,
        num_kv_heads=8,
        ffn_dim=11008,
        max_seq_len=4096,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        dropout=0.0,
        tie_word_embeddings=True,
    ),
}


def get_model_config(name: str = "evolve_100m") -> ModelConfig:
    """Return a fresh copy of a named ModelConfig preset."""
    if name not in MODEL_PRESETS:
        available = ", ".join(sorted(MODEL_PRESETS.keys()))
        raise ValueError(f"Unknown model preset '{name}'. Available: {available}")
    return replace(MODEL_PRESETS[name])


@dataclass
class TrainConfig:
    """Training hyperparameters supporting both CPU pilot runs and GPU full runs."""

    batch_size: int = 2
    grad_accum_steps: int = 8
    seq_len: int = 256
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 50
    max_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    betas: tuple[float, float] = (0.9, 0.95)
    eval_interval: int = 50
    eval_steps: int = 10
    save_interval: int = 100
    log_interval: int = 10
    device: str = field(default_factory=default_device)
    use_amp: bool = True
    seed: int = 42
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.device == "cpu":
            self.use_amp = False


@dataclass
class MemoryConfig:
    """Configuration for the local vector/episodic memory engine."""

    top_k: int = 5
    similarity_threshold: float = 0.25
    max_entries: int = 10000
    embedding_dim: int = 256
    persist_filename: str = "memory_store.json"
    collection_name: str = "evolve_memory"
    enable_temporal_decay: bool = True
    decay_half_life_days: float = 30.0


@dataclass
class SkillConfig:
    """Configuration for the dynamic skill/tool execution engine."""

    max_tool_calls: int = 5
    timeout_sec: float = 10.0
    allow_web_search: bool = False
    allow_code_exec: bool = False
    registry_file: Optional[str] = None


@dataclass
class RetrainConfig:
    """Configuration for continual LoRA / replay-buffer retraining."""

    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    lora_targets: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "w_gate",
        "w_up",
        "w_down",
    )
    learning_rate: float = 1e-4
    batch_size: int = 2
    epochs: int = 1
    replay_ratio: float = 0.2
    min_feedback_score: float = 0.6
    max_retrain_samples: int = 1000
    merge_on_save: bool = False


@dataclass
class PathsConfig:
    """Project directory layout rooted at the repository directory."""

    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent)

    @property
    def data_dir(self) -> Path:
        return self.root_dir / "data"

    @property
    def raw_text_dir(self) -> Path:
        return self.data_dir / "raw_text"

    @property
    def tokenizer_dir(self) -> Path:
        return self.data_dir / "tokenizer"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def memory_db_dir(self) -> Path:
        return self.data_dir / "memory_db"

    @property
    def checkpoints_dir(self) -> Path:
        return self.data_dir / "checkpoints"

    @property
    def retrain_data_dir(self) -> Path:
        return self.data_dir / "retrain_data"

    def ensure_dirs(self) -> None:
        """Create all configured project data directories if missing."""
        for path in (
            self.data_dir,
            self.raw_text_dir,
            self.tokenizer_dir,
            self.processed_dir,
            self.memory_db_dir,
            self.checkpoints_dir,
            self.retrain_data_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
