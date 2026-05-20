import torch
import os
import sys
import argparse
import pathlib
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
GCS_BUCKET    = os.getenv("GCS_BUCKET", "gs://medical-coding-llm-finetuning-496014")
GCP_PROJECT   = os.getenv("GCP_PROJECT", "")
EXPERIMENT    = os.getenv("VERTEX_EXPERIMENT_STAGE2", "medical-coding-stage2")
HF_TOKEN      = os.getenv("HF_TOKEN")

# Stage 2 starts from the Stage 1 merged model
BASE_MODEL  = f"{GCS_BUCKET}/models/stage1_merged"
TRAIN_DATA  = f"{GCS_BUCKET}/data/stage2/train.jsonl"
VAL_DATA    = f"{GCS_BUCKET}/data/stage2/val.jsonl"
LOCAL_OUTPUT_DIR = "/tmp/stage2_output"

# ── Hyperparameters ────────────────────────────────────────────────────────
if IS_SMOKE_TEST:
    NUM_EPOCHS     = 1
    MAX_STEPS      = 10
    BATCH_SIZE     = 1
    GRAD_ACCUM     = 1
    MAX_SEQ_LENGTH = 128
    SAVE_STEPS     = 5
    EVAL_STEPS     = 5
    LOGGING_STEPS  = 1
    LOAD_IN_4BIT   = False
    print("=" * 50)
    print("SMOKE TEST MODE — 10 steps, CPU, no quantization")
    print("=" * 50)
else:
    NUM_EPOCHS     = 3        # 3 epochs for robustness learning
    MAX_STEPS      = -1
    BATCH_SIZE     = 4
    GRAD_ACCUM     = 16       # effective batch = 64
    MAX_SEQ_LENGTH = 256      # stage2 notes are longer than stage1 codes
    SAVE_STEPS     = 500
    EVAL_STEPS     = 500
    LOGGING_STEPS  = 50
    LOAD_IN_4BIT   = True


# ── Download model from GCS using Python client ───────────────────────────
def download_model_from_gcs(gcs_path: str, local_dir: str) -> str:
    """
    Downloads a model from GCS to a local directory.
    Returns the local directory path.
    Stage 2 loads from GCS since the merged model is stored there.
    """
    from google.cloud import storage

    if os.path.exists(local_dir) and os.listdir(local_dir):
        print(f"Model already at {local_dir} — skipping download.")
        return local_dir

    bucket_name = gcs_path.replace("gs://", "").split("/")[0]
    prefix      = "/".join(gcs_path.replace("gs://", "").split("/")[1:])

    os.makedirs(local_dir, exist_ok=True)
    client = storage.Client()
    blobs  = list(client.list_blobs(bucket_name, prefix=prefix))

    print(f"Downloading {len(blobs)} files from {gcs_path} → {local_dir}")
    for blob in blobs:
        relative   = blob.name[len(prefix):].lstrip("/")
        if not relative:
            continue
        local_file = os.path.join(local_dir, relative)
        os.makedirs(os.path.dirname(local_file), exist_ok=True)
        blob.download_to_filename(local_file)
        print(f"  ✓ {relative}")

    print("Model download complete.")
    return local_dir


# ── GCS upload helper ──────────────────────────────────────────────────────
def upload_to_gcs(local_dir: str, gcs_path: str):
    from google.cloud import storage

    bucket_name = gcs_path.replace("gs://", "").split("/")[0]
    prefix      = "/".join(gcs_path.replace("gs://", "").split("/")[1:])
    client      = storage.Client()
    bucket      = client.bucket(bucket_name)
    local_path  = pathlib.Path(local_dir)
    uploaded    = 0

    print(f"\nUploading {local_dir} → {gcs_path} ...")
    for file_path in local_path.rglob("*"):
        if file_path.is_file():
            relative  = file_path.relative_to(local_path)
            blob_name = f"{prefix}/{relative}".replace("\\", "/")
            bucket.blob(blob_name).upload_from_filename(str(file_path))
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
        aip.start_run(run_name=f"stage2-r128-ep{NUM_EPOCHS}-bs{BATCH_SIZE}")
        aip.log_params({
            "base_model":    "stage1_merged",
            "lora_r":        128,
            "learning_rate": 5e-5,
            "epochs":        NUM_EPOCHS,
            "batch_size":    BATCH_SIZE * GRAD_ACCUM,
            "dataset":       "stage2_clinical_variations",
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
    Stage 2 dataset has the same Gemma chat template format as Stage 1.
    Clinical notes go in the prompt, ICD codes in the completion.
    Notes can be 400+ tokens so MAX_SEQ_LENGTH=256 truncates naturally.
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


# ── Main ───────────────────────────────────────────────────────────────────
def train():
    print(f"\nEnvironment: {'SMOKE TEST' if IS_SMOKE_TEST else 'GPU TRAINING'}")
    print(f"Base model:  {BASE_MODEL}")
    print(f"Train data:  {TRAIN_DATA}")
    print(f"Output dir:  {LOCAL_OUTPUT_DIR} → {GCS_BUCKET}/checkpoints/stage2")
    print(f"Epochs:      {NUM_EPOCHS}")
    print(f"Batch size:  {BATCH_SIZE} (effective: {BATCH_SIZE * GRAD_ACCUM})")

    init_vertex()

    # ── Resolve base model ──
    # Stage 2 loads the Stage 1 merged model from GCS
    if IS_SMOKE_TEST:
        # Smoke test uses the original Gemma model (already cached locally)
        local_base_model = "google/gemma-3-4b-it"
    else:
        # Download Stage 1 merged model from GCS
        local_base_model = download_model_from_gcs(
            BASE_MODEL,
            "/tmp/stage1_merged"
        )

    # ── Tokenizer ──
    print(f"\nLoading tokenizer from {local_base_model} ...")
    tokenizer = AutoTokenizer.from_pretrained(
        local_base_model,
        use_fast=True,
        token=HF_TOKEN,
    )
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── Model ──
    print("Loading model...")
    if LOAD_IN_4BIT:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            local_base_model,
            quantization_config=bnb_config,
            device_map="auto",
            token=HF_TOKEN,
            attn_implementation="eager",
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            local_base_model,
            dtype=torch.float32,
            device_map="cpu",
            token=HF_TOKEN,
        )

    print(f"Parameters: {model.num_parameters():,}")

    # ── LoRA — higher rank than Stage 1 for robustness learning ──
    # r=128 gives the adapter more capacity to learn clinical variation patterns
    # No embed_tokens/lm_head here — vocabulary is already adapted from Stage 1
    lora_config = LoraConfig(
        r=128,
        lora_alpha=256,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Dataset ──
    print("\nLoading Stage 2 dataset...")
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
        learning_rate=5e-5,           # lower LR than Stage 1 — fine-tuning
        lr_scheduler_type="cosine",
        warmup_steps=50,
        bf16=False,
        fp16=False,                   # QLoRA handles precision internally
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=2,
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
    print("\nStarting Stage 2 training...")
    trainer.train()

    # ── Evaluate ──
    print("\nFinal evaluation...")
    eval_results = trainer.evaluate()
    print(f"Eval loss:   {eval_results['eval_loss']:.4f}")
    print(f"Perplexity:  {torch.exp(torch.tensor(eval_results['eval_loss'])):.2f}")

    # ── Save adapter locally ──
    local_adapter = os.path.join(LOCAL_OUTPUT_DIR, "adapter")
    os.makedirs(local_adapter, exist_ok=True)
    print(f"\nSaving Stage 2 adapter to {local_adapter} ...")
    trainer.model.save_pretrained(local_adapter)
    tokenizer.save_pretrained(local_adapter)
    print("Local save complete.")

    # ── Upload to GCS ──
    if not IS_SMOKE_TEST:
        upload_to_gcs(
            local_dir=local_adapter,
            gcs_path=f"{GCS_BUCKET}/checkpoints/stage2/adapter"
        )
        upload_to_gcs(
            local_dir=LOCAL_OUTPUT_DIR,
            gcs_path=f"{GCS_BUCKET}/checkpoints/stage2"
        )

    end_vertex({"final_eval_loss": eval_results["eval_loss"]})

    print("\n" + "=" * 50)
    print("Stage 2 training complete!")
    print(f"Adapter: {GCS_BUCKET}/checkpoints/stage2/adapter")
    print("=" * 50)
    print("\nNext step: Run merge_adapter_stage2.py to merge Stage 2 adapter.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    train()