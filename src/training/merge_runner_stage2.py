import os
import torch
import shutil
import warnings
import pathlib
from google.cloud import storage

GCS_BUCKET   = os.environ.get("GCS_BUCKET", "gs://medical-coding-llm-finetuning-496014")
HF_TOKEN     = os.environ.get("HF_TOKEN")

# Stage 2 merges adapter into Stage 1 merged model
STAGE1_MODEL = f"{GCS_BUCKET}/models/stage1_merged"
ADAPTER_GCS  = f"{GCS_BUCKET}/checkpoints/stage2/adapter"
MERGED_GCS   = f"{GCS_BUCKET}/models/stage2_merged"


def parse_gcs(gcs_path: str):
    path        = gcs_path.replace("gs://", "")
    bucket_name = path.split("/")[0]
    prefix      = "/".join(path.split("/")[1:])
    return bucket_name, prefix


def download_from_gcs(gcs_path: str, local_dir: str):
    os.makedirs(local_dir, exist_ok=True)
    bucket_name, prefix = parse_gcs(gcs_path)
    client = storage.Client()
    blobs  = list(client.list_blobs(bucket_name, prefix=prefix))
    print(f"Downloading {len(blobs)} files from {gcs_path} → {local_dir}")
    for blob in blobs:
        relative = blob.name[len(prefix):].lstrip("/")
        if not relative:
            continue
        local_file = os.path.join(local_dir, relative)
        os.makedirs(os.path.dirname(local_file), exist_ok=True)
        blob.download_to_filename(local_file)
        print(f"  ✓ {relative}")
    print("Download complete.")


def upload_to_gcs(local_dir: str, gcs_path: str):
    bucket_name, prefix = parse_gcs(gcs_path)
    client     = storage.Client()
    bucket     = client.bucket(bucket_name)
    local_path = pathlib.Path(local_dir)
    uploaded   = 0
    print(f"\nUploading {local_dir} → {gcs_path} ...")
    for file_path in local_path.rglob("*"):
        if file_path.is_file():
            relative  = file_path.relative_to(local_path)
            blob_name = f"{prefix}/{relative}".replace("\\", "/")
            bucket.blob(blob_name).upload_from_filename(str(file_path))
            print(f"  ✓ {blob_name}")
            uploaded += 1
    print(f"Upload complete — {uploaded} files → {gcs_path}")


# ── Step 1: Download Stage 1 merged model ─────────────────────────────────
local_base = "/tmp/stage1_merged"
download_from_gcs(STAGE1_MODEL, local_base)

# ── Step 2: Download Stage 2 adapter ──────────────────────────────────────
local_adapter = "/tmp/stage2_adapter"
download_from_gcs(ADAPTER_GCS, local_adapter)

# ── Step 3: Load Stage 1 merged model ─────────────────────────────────────
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

print(f"\nLoading Stage 1 merged model from {local_base} ...")
base_model = AutoModelForCausalLM.from_pretrained(
    local_base,
    dtype=torch.float16,
    device_map="cpu",
)
print(f"Base model loaded: {base_model.num_parameters():,} parameters")

# ── Step 4: Load Stage 2 adapter ──────────────────────────────────────────
print(f"\nLoading Stage 2 LoRA adapter from {local_adapter} ...")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    model = PeftModel.from_pretrained(
        base_model,
        local_adapter,
        is_trainable=False,
    )
print("Adapter loaded.")

# ── Step 5: Merge ─────────────────────────────────────────────────────────
print("\nMerging Stage 2 LoRA weights ...")
merged = model.merge_and_unload()
print(f"Merge complete: {merged.num_parameters():,} parameters")

# ── Step 6: Save locally ──────────────────────────────────────────────────
local_merged = "/tmp/stage2_merged"
os.makedirs(local_merged, exist_ok=True)
print(f"\nSaving to {local_merged} ...")
merged.save_pretrained(local_merged, safe_serialization=True)
AutoTokenizer.from_pretrained(local_adapter).save_pretrained(local_merged)
print("Saved.")

# ── Step 7: Upload to GCS ─────────────────────────────────────────────────
upload_to_gcs(local_merged, MERGED_GCS)

# ── Step 8: Cleanup ───────────────────────────────────────────────────────
shutil.rmtree(local_merged,  ignore_errors=True)
shutil.rmtree(local_adapter, ignore_errors=True)
shutil.rmtree(local_base,    ignore_errors=True)

print("\n" + "=" * 50)
print("Stage 2 merge complete!")
print(f"Final model at: {MERGED_GCS}")
print("=" * 50)
print("\nNext step: Evaluation and serving.")