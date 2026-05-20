import os
from dotenv import load_dotenv

load_dotenv()

GCS_BUCKET  = os.getenv("GCS_BUCKET", "gs://medical-coding-llm-finetuning-496014")
HF_TOKEN    = os.getenv("HF_TOKEN")
BASE_MODEL  = "google/gemma-3-4b-it"
ADAPTER_GCS = f"{GCS_BUCKET}/checkpoints/stage1/adapter"
MERGED_GCS  = f"{GCS_BUCKET}/models/stage1_merged"

MERGE_SCRIPT = '''
import os
import torch
import shutil
import warnings
import tempfile

GCS_BUCKET  = os.environ["GCS_BUCKET"]
HF_TOKEN    = os.environ["HF_TOKEN"]
BASE_MODEL  = "google/gemma-3-4b-it"
ADAPTER_GCS = f"{GCS_BUCKET}/checkpoints/stage1/adapter"
MERGED_GCS  = f"{GCS_BUCKET}/models/stage1_merged"

def upload_to_gcs(local_dir, gcs_path):
    import pathlib
    from google.cloud import storage
    print(f"Uploading {local_dir} to {gcs_path} ...")
    bucket_name = gcs_path.replace("gs://", "").split("/")[0]
    prefix = "/".join(gcs_path.replace("gs://", "").split("/")[1:])
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    local_path = pathlib.Path(local_dir)
    uploaded = 0
    for file_path in local_path.rglob("*"):
        if file_path.is_file():
            relative = file_path.relative_to(local_path)
            blob_name = f"{prefix}/{relative}".replace("\\\\", "/")
            bucket.blob(blob_name).upload_from_filename(str(file_path))
            print(f"  uploaded: {blob_name}")
            uploaded += 1
    print(f"Upload complete — {uploaded} files")

import subprocess
local_adapter = "/tmp/stage1_adapter"
os.makedirs(local_adapter, exist_ok=True)
print("Downloading adapter from GCS...")
subprocess.run(f"gcloud storage cp -r \\"{ADAPTER_GCS}/*\\" {local_adapter}", shell=True, check=True)
print("Download complete.")

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, dtype=torch.float16, device_map="cpu", token=HF_TOKEN
)
print(f"Base model loaded: {base_model.num_parameters():,} parameters")

print("Loading LoRA adapter...")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    model = PeftModel.from_pretrained(base_model, local_adapter, is_trainable=False)
print("Adapter loaded.")

print("Merging weights...")
merged = model.merge_and_unload()
print(f"Merged: {merged.num_parameters():,} parameters")

local_merged = "/tmp/stage1_merged"
os.makedirs(local_merged, exist_ok=True)
print(f"Saving to {local_merged}...")
merged.save_pretrained(local_merged, safe_serialization=True)
AutoTokenizer.from_pretrained(local_adapter, token=HF_TOKEN).save_pretrained(local_merged)
print("Saved.")

upload_to_gcs(local_merged, MERGED_GCS)
shutil.rmtree(local_merged, ignore_errors=True)

print("=" * 50)
print("Merge complete!")
print(f"Merged model at: {MERGED_GCS}")
'''

def submit_merge_job():
    import tempfile
    import subprocess

    # Write merge script to a temp file and copy to GCS
    script_path = "src/training/_merge_runner.py"
    with open(script_path, "w") as f:
        f.write(MERGE_SCRIPT)
    print(f"Merge script written to {script_path}")

    # Rebuild Docker image with the new script (reuses cached layers)
    print("\nRebuilding Docker image...")
    subprocess.run(
        "docker build -f docker/Dockerfile.train "
        "-t us-central1-docker.pkg.dev/llm-finetuning-496014/ml-images/training:merge .",
        shell=True, check=True
    )

    print("\nPushing Docker image...")
    subprocess.run(
        "docker push us-central1-docker.pkg.dev/llm-finetuning-496014/ml-images/training:merge",
        shell=True, check=True
    )

    # Write vertex job yaml for merge
    vertex_yaml = f"""workerPoolSpecs:
  - machineSpec:
      machineType: n1-highmem-16
      acceleratorCount: 0
    replicaCount: 1
    containerSpec:
      imageUri: us-central1-docker.pkg.dev/llm-finetuning-496014/ml-images/training:merge
      command:
        - python
        - src/training/_merge_runner.py
      env:
        - name: GCS_BUCKET
          value: "{GCS_BUCKET}"
        - name: HF_TOKEN
          value: "{HF_TOKEN}"
        - name: PYTHONUTF8
          value: "1"
"""
    with open("vertex-merge.yaml", "w") as f:
        f.write(vertex_yaml)
    print("vertex-merge.yaml written.")

    # Submit job
    result = subprocess.run(
        "gcloud ai custom-jobs create "
        "--region=us-central1 "
        "--display-name=medical-coding-stage1-merge "
        "--config=vertex-merge.yaml "
        "--project=llm-finetuning-496014",
        shell=True, check=True
    )
    print("\nMerge job submitted to Vertex AI!")
    print("Monitor at: https://console.cloud.google.com/vertex-ai/training/custom-jobs?project=llm-finetuning-496014")

if __name__ == "__main__":
    submit_merge_job()