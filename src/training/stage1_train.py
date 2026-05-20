import torch
import os
import sys
import argparse
from dotenv import load_dotenv
from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from trl import SFTTrainer, SFTConfig

load_dotenv()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ── Environment detection ──────────────────────────────────────────────────
IS_SMOKE_TEST = "--smoke-test" in sys.argv
IS_GKE        = os.path.exists("/gcs")
GCS_BUCKET    = os.getenv("GCS_BUCKET", "gs://medical-coding-llm-finetuning-496014")
GCP_PROJECT   = os.getenv("GCP_PROJECT", "")
EXPERIMENT    = os.getenv("VERTEX_EXPERIMENT_STAGE1", "medical-coding-stage1")

TRAIN_DATA = f"{GCS_BUCKET}/data/stage1/train.jsonl"
VAL_DATA   = f"{GCS_BUCKET}/data/stage1/val.jsonl"

# Local output dir inside container — uploaded to GCS after training
LOCAL_OUTPUT_DIR = "/tmp/stage1_output"

BASE_MODEL = "google/gemma-3-4b-it"

# ── Hyperparameters ────────────────────────────────────────────────────────
if IS_SMOKE_TEST:
    NUM_EPOCHS     = 1
    MAX_STEPS      = 10
    BATCH_SIZE     = 1
    GRAD_ACCUM     = 1
    MAX_SEQ_LENGTH = 64
    SAVE_STEPS     = 5
    EVAL_STEPS     = 5
    LOGGING_STEPS  = 1
    LOAD_IN_4BIT   = False
    print("=" * 50)
    print("SMOKE TEST MODE — 10 steps, CPU, no quantization")
    print("=" * 50)
else:
    NUM_EPOCHS     = 1        # 1 epoch = 96.4% accuracy (proven)
    MAX_STEPS      = -1
    BATCH_SIZE     = 4        # fits T4 16GB with expandable_segments
    GRAD_ACCUM     = 16       # effective batch = 64
    MAX_SEQ_LENGTH = 128
    SAVE_STEPS     = 500      # save frequently to capture progress
    EVAL_STEPS     = 500
    LOGGING_STEPS  = 50
    LOAD_IN_4BIT   = True

# ── GCS upload helper ──────────────────────────────────────────────────────
def upload_to_gcs(local_dir: str, gcs_path: str):
    """Upload a local directory to GCS using google-cloud-storage."""
    import pathlib
    from google.cloud import storage

    print(f"\nUploading {local_dir} → {gcs_path} ...")

    bucket_name = gcs_path.replace("gs://", "").split("/")[0]
    prefix      = "/".join(gcs_path.replace("gs://", "").split("/")[1:])

    client = storage.Client()
    bucket = client.bucket(bucket_name)

    local_path = pathlib.Path(local_dir)
    uploaded   = 0

    for file_path in local_path.rglob("*"):
        if file_path.is_file():
            relative  = file_path.relative_to(local_path)
            blob_name = f"{prefix}/{relative}".replace("\\", "/")
            blob      = bucket.blob(blob_name)
            blob.upload_from_filename(str(file_path))
            print(f"  ✓ {blob_name}")
            uploaded += 1

    print(f"Upload complete — {uploaded} files → {gcs_path}")

# ── Vertex AI tracking ─────────────────────────────────────────────────────
def init_vertex():
    if IS_SMOKE_TEST or not GCP_PROJECT:
        return
    try:
        import google.cloud.aiplatform as aip
        aip.init(project=GCP_PROJECT, location="us-central1", experiment=EXPERIMENT)
        aip.start_run(run_name=f"stage1-r64-ep{NUM_EPOCHS}-bs{BATCH_SIZE}")
        aip.log_params({
            "base_model":    BASE_MODEL,
            "lora_r":        64,
            "learning_rate": 1e-4,
            "epochs":        NUM_EPOCHS,
            "batch_size":    BATCH_SIZE * GRAD_ACCUM,
        })
    except Exception as e:
        print(f"Vertex tracking skipped: {e}")

def end_vertex(metrics: dict):
    if IS_SMOKE_TEST or not GCP_PROJECT:
        return
    try:
        import google.cloud.aiplatform as aip
        aip.log_metrics(metrics)
        aip.end_run()
    except Exception as e:
        print(f"Vertex metrics skipped: {e}")

# ── Convert text JSONL → prompt/completion format ──────────────────────────
def convert_to_prompt_completion(dataset):
    """
    TRL 1.4.0 uses prompt/completion fields with completion_only_loss=True.
    Split at <start_of_turn>model so loss only applies to the ICD code output.
    """
    prompts     = []
    completions = []

    for row in dataset:
        text   = row["text"]
        marker = "<start_of_turn>model\n"
        if marker in text:
            parts = text.split(marker, 1)
            prompts.append(parts[0] + marker)
            completions.append(parts[1])
        else:
            prompts.append(text)
            completions.append("")

    return Dataset.from_dict({"prompt": prompts, "completion": completions})


# ── Main training function ─────────────────────────────────────────────────
def train():
    print(f"\nEnvironment: {'SMOKE TEST' if IS_SMOKE_TEST else 'GPU TRAINING'}")
    print(f"Train data:  {TRAIN_DATA}")
    print(f"Output dir:  {LOCAL_OUTPUT_DIR} → {GCS_BUCKET}/checkpoints/stage1")
    print(f"Epochs:      {NUM_EPOCHS}")
    print(f"Batch size:  {BATCH_SIZE} (effective: {BATCH_SIZE * GRAD_ACCUM})")

    init_vertex()

    # ── Tokenizer ──
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        use_fast=True,
        token=os.getenv("HF_TOKEN"),
    )
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── Model ──
    print("Loading model...")
    if LOAD_IN_4BIT:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,  # T4 uses fp16
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=bnb_config,
            device_map="auto",
            token=os.getenv("HF_TOKEN"),
            attn_implementation="eager",
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            dtype=torch.float32,
            device_map="cpu",
            token=os.getenv("HF_TOKEN"),
        )

    print(f"Parameters: {model.num_parameters():,}")

    # ── LoRA ──
    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "embed_tokens", "lm_head",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Dataset ──
    print("\nLoading dataset...")
    raw_train = load_dataset("json", data_files=TRAIN_DATA, split="train")
    raw_val   = load_dataset("json", data_files=VAL_DATA,   split="train")

    if IS_SMOKE_TEST:
        raw_train = raw_train.select(range(50))
        raw_val   = raw_val.select(range(10))

    train_dataset = convert_to_prompt_completion(raw_train)
    val_dataset   = convert_to_prompt_completion(raw_val)

    print(f"Train: {len(train_dataset):,} | Val: {len(val_dataset):,}")

    # ── SFT Config ──
    os.makedirs(LOCAL_OUTPUT_DIR, exist_ok=True)

    sft_config = SFTConfig(
        output_dir=LOCAL_OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        max_steps=MAX_STEPS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        bf16=False,
        fp16=False,           # QLoRA handles precision internally
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=2,   # keep only 2 checkpoints to save disk space
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        dataloader_num_workers=0,
        max_length=MAX_SEQ_LENGTH,
        completion_only_loss=True,
        gradient_checkpointing=not IS_SMOKE_TEST,
    )

    # ── Trainer ──
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )

    # ── Train ──
    print("\nStarting training...")
    trainer.train()

    # ── Evaluate ──
    print("\nFinal evaluation...")
    eval_results = trainer.evaluate()
    print(f"Eval loss:   {eval_results['eval_loss']:.4f}")
    print(f"Perplexity:  {torch.exp(torch.tensor(eval_results['eval_loss'])):.2f}")

    # ── Save adapter locally ──
    local_adapter = os.path.join(LOCAL_OUTPUT_DIR, "adapter")
    os.makedirs(local_adapter, exist_ok=True)
    print(f"\nSaving adapter to {local_adapter}...")
    trainer.model.save_pretrained(local_adapter)
    tokenizer.save_pretrained(local_adapter)
    print("Local save complete.")

    # ── Upload everything to GCS ──
    if not IS_SMOKE_TEST:
        upload_to_gcs(
            local_dir=local_adapter,
            gcs_path=f"{GCS_BUCKET}/checkpoints/stage1/adapter"
        )
        upload_to_gcs(
            local_dir=LOCAL_OUTPUT_DIR,
            gcs_path=f"{GCS_BUCKET}/checkpoints/stage1"
        )

    end_vertex({"final_eval_loss": eval_results["eval_loss"]})

    print("\n" + "=" * 50)
    print("Stage 1 training complete!")
    print(f"Adapter: {GCS_BUCKET}/checkpoints/stage1/adapter")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    train()