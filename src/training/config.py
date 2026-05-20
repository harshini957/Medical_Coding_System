from dataclasses import dataclass, field
import os

@dataclass
class Stage1Config:
    # model
    base_model: str = "google/gemma-3-4b-it"

    # qlora
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True

    # lora
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "embed_tokens", "lm_head"
    ])

    # training
    num_train_epochs: int = 10
    per_device_train_batch_size: int = 32
    gradient_accumulation_steps: int = 2
    learning_rate: float = 1e-4
    max_seq_length: int = 128
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"

    # gcp
    output_dir: str = os.getenv("GCS_BUCKET", "gs://medical-coding") + "/checkpoints/stage1"
    gcp_project: str = os.getenv("GCP_PROJECT", "")
    experiment_name: str = "medical-coding-stage1"


@dataclass
class Stage2Config:
    # model — starts from stage1 merged
    base_model: str = os.getenv("GCS_BUCKET", "gs://medical-coding") + "/models/stage1_merged"

    # qlora
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True

    # lora — higher rank for stage 2
    lora_r: int = 128
    lora_alpha: int = 256
    lora_dropout: float = 0.05
    target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])

    # training — lower lr to preserve stage 1 knowledge
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 5e-5
    max_seq_length: int = 512
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"

    # gcp
    output_dir: str = os.getenv("GCS_BUCKET", "gs://medical-coding") + "/checkpoints/stage2"
    gcp_project: str = os.getenv("GCP_PROJECT", "")
    experiment_name: str = "medical-coding-stage2"