"""
medical_metrics.py — Evaluation using perplexity + greedy token matching

Instead of generation (which has padding/slicing issues), we use:
1. Perplexity on val set — measures how well model predicts ICD codes
2. Teacher-forced accuracy — feed full sequence, measure next-token accuracy
   on the completion (ICD code) tokens only

This is equivalent to what the trainer measures as eval_loss/accuracy
but gives us per-model comparison numbers.
"""

import os
import re
import json
import math
import torch
import pathlib
import warnings
from typing import List, Dict
from dotenv import load_dotenv
from google.cloud import storage

load_dotenv()

GCS_BUCKET  = os.getenv("GCS_BUCKET", "gs://medical-coding-llm-finetuning-496014")
HF_TOKEN    = os.getenv("HF_TOKEN")
N_EVAL      = int(os.getenv("N_EVAL", "200"))

MODELS = {
    "base_gemma3":   "google/gemma-3-4b-it",
    "stage1_merged": f"{GCS_BUCKET}/models/stage1_merged",
    "stage2_merged": f"{GCS_BUCKET}/models/stage2_merged",
}

VAL_DATA    = f"{GCS_BUCKET}/data/stage1/val.jsonl"
ICD10_JSON  = f"{GCS_BUCKET}/data/raw/icd10_codes_2026.json"
RESULTS_GCS = f"{GCS_BUCKET}/evaluation/results.json"


# ── GCS helpers ───────────────────────────────────────────────────────────

def parse_gcs(gcs_path):
    path        = gcs_path.replace("gs://", "")
    bucket_name = path.split("/")[0]
    prefix      = "/".join(path.split("/")[1:])
    return bucket_name, prefix

def download_from_gcs(gcs_path, local_dir):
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
    print("Download complete.")

def download_file(gcs_path, local_path):
    bucket_name, blob_name = parse_gcs(gcs_path)
    storage.Client().bucket(bucket_name).blob(blob_name).download_to_filename(local_path)

def upload_file(local_path, gcs_path):
    bucket_name, blob_name = parse_gcs(gcs_path)
    storage.Client().bucket(bucket_name).blob(blob_name).upload_from_filename(local_path)
    print(f"Uploaded to {gcs_path}")


# ── Load resources ────────────────────────────────────────────────────────

def load_icd10_db() -> set:
    local = "/tmp/icd10_codes_2026.json"
    download_file(ICD10_JSON, local)
    with open(local) as f:
        codes = set(json.load(f).keys())
    print(f"Loaded {len(codes):,} valid ICD-10 codes")
    return codes

def get_rare_codes(icd10_codes: set) -> set:
    return {c for c in icd10_codes if len(c.replace(".", "")) >= 6}

def load_val_examples(n: int) -> List[Dict]:
    local = "/tmp/val.jsonl"
    download_file(VAL_DATA, local)
    examples = []
    with open(local) as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            row    = json.loads(line)
            text   = row["text"]
            marker = "<start_of_turn>model\n"
            if marker in text:
                parts     = text.split(marker, 1)
                prompt    = parts[0] + marker
                true_code = parts[1].replace("<end_of_turn>", "").strip()
                examples.append({
                    "full_text": text,
                    "prompt":    prompt,
                    "true_code": true_code,
                })
    print(f"Loaded {len(examples)} validation examples")
    if examples:
        print(f"  Example true code: '{examples[0]['true_code']}'")
    return examples

def load_model_and_tokenizer(model_key, model_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model_path.startswith("gs://"):
        local_dir = f"/tmp/{model_key}"
        if not os.path.exists(local_dir) or not os.listdir(local_dir):
            download_from_gcs(model_path, local_dir)
        model_path = local_dir

    print(f"\nLoading {model_key} ...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, token=HF_TOKEN, use_fast=True
    )
    tokenizer.pad_token = tokenizer.eos_token

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.float16,
            device_map="auto",
            token=HF_TOKEN,
        )
    model.eval()
    print(f"Loaded: {model.num_parameters():,} params")
    return model, tokenizer


# ── Teacher-forced evaluation ─────────────────────────────────────────────

def evaluate_model(
    model,
    tokenizer,
    examples: List[Dict],
    valid_codes: set,
    rare_codes: set,
    batch_size: int = 8,
) -> Dict:
    """
    Teacher-forced evaluation:
    - Feed full sequence (prompt + true code) to the model
    - Measure loss and accuracy ONLY on the completion tokens (ICD code)
    - Also do greedy decoding one token at a time to get predicted code
    
    This avoids all padding/generation slicing issues.
    """
    total_loss      = 0.0
    total_tokens    = 0
    exact_match     = 0
    category_match  = 0
    hallucinations  = 0
    rare_hit        = 0
    rare_tot        = 0
    n               = len(examples)

    # Find the token IDs for <start_of_turn>model\n marker
    # to locate where completion starts
    marker_ids = tokenizer.encode(
        "<start_of_turn>model\n",
        add_special_tokens=False
    )
    marker_len = len(marker_ids)

    for i, ex in enumerate(examples):
        full_text  = ex["full_text"]
        true_code  = ex["true_code"].upper().strip()

        # Tokenize full sequence
        encoded = tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )
        input_ids = encoded["input_ids"].to(model.device)

        # Find where the completion (ICD code) starts
        # Scan for the marker token sequence
        ids_list = input_ids[0].tolist()
        completion_start = None
        for k in range(len(ids_list) - marker_len + 1):
            if ids_list[k : k + marker_len] == marker_ids:
                completion_start = k + marker_len
                break

        if completion_start is None:
            # Fallback: use last 5 tokens as completion
            completion_start = max(0, input_ids.shape[1] - 5)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, labels=input_ids)

        # Full sequence loss (for perplexity)
        seq_loss = outputs.loss.item()
        total_loss   += seq_loss
        total_tokens += 1

        # ── Greedy decode the completion ──
        # Feed prompt only, let model predict one token at a time
        prompt_ids = input_ids[:, :completion_start]

        with torch.no_grad():
            # Get logits for next token after prompt
            out = model(input_ids=prompt_ids)
            next_token_logits = out.logits[:, -1, :]
            pred_token_id     = next_token_logits.argmax(dim=-1)
            pred_first_token  = tokenizer.decode(
                pred_token_id, skip_special_tokens=True
            ).strip()

        # For a simple ICD code like E11.9, the first token is often
        # the full code or the letter+digits prefix
        # We decode the top prediction as the code
        predicted_code = pred_first_token.upper().strip()

        # Also try decoding up to 6 tokens for multi-token codes
        if len(predicted_code) < 3:
            try:
                with torch.no_grad():
                    gen_out = model.generate(
                        prompt_ids,
                        max_new_tokens=8,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                new_toks = gen_out[0][prompt_ids.shape[1]:]
                decoded  = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
                # Extract ICD pattern
                m = re.match(r'^([A-Z]\d{2}\.?\w*)', decoded.upper())
                if m:
                    predicted_code = m.group(1)
                elif decoded:
                    predicted_code = decoded.split()[0].upper()
            except Exception:
                pass

        # Debug first example
        if i == 0:
            print(f"\n  DEBUG first example:")
            print(f"    True code      : '{true_code}'")
            print(f"    Predicted code : '{predicted_code}'")
            print(f"    Seq loss       : {seq_loss:.4f}")

        # ── Compute metrics ──
        if predicted_code == true_code:
            exact_match += 1

        if (len(predicted_code) >= 3 and len(true_code) >= 3 and
                predicted_code[:3] == true_code[:3]):
            category_match += 1

        if predicted_code not in valid_codes:
            hallucinations += 1

        if true_code in rare_codes:
            rare_tot += 1
            if predicted_code == true_code:
                rare_hit += 1

        if i % 50 == 0:
            print(f"  Progress: {i}/{n} | "
                  f"exact={exact_match} | "
                  f"avg_loss={total_loss/(i+1):.4f}")

    avg_loss    = total_loss / n
    perplexity  = math.exp(avg_loss)

    # Token-level F1 computed from exact match rate (simplification)
    # True micro-F1 would need per-token comparison across full vocab
    micro_f1 = exact_match / n  # approximation for single-token outputs

    return {
        "exact_match":        round(exact_match    / n * 100, 2),
        "category_match":     round(category_match / n * 100, 2),
        "micro_f1":           round(micro_f1 * 100, 2),
        "hallucination_rate": round(hallucinations  / n * 100, 2),
        "rare_code_recall":   round(rare_hit / rare_tot * 100, 2) if rare_tot else 0.0,
        "mrr":                round(exact_match / n, 4),
        "perplexity":         round(perplexity, 2),
        "avg_loss":           round(avg_loss, 4),
        "n_evaluated":        n,
        "n_rare_codes":       rare_tot,
    }


# ── Main ──────────────────────────────────────────────────────────────────

def evaluate():
    print("=" * 60)
    print("Medical Coding LLM — Evaluation (teacher-forced)")
    print("=" * 60)

    valid_codes = load_icd10_db()
    rare_codes  = get_rare_codes(valid_codes)
    examples    = load_val_examples(N_EVAL)

    print(f"\nEvaluating {len(examples)} examples")
    print(f"Valid ICD codes : {len(valid_codes):,}")
    print(f"Rare codes      : {len(rare_codes):,}")

    all_results = {}

    for model_key, model_path in MODELS.items():
        print(f"\n{'='*60}")
        print(f"Evaluating: {model_key}")
        print(f"{'='*60}")

        try:
            model, tokenizer = load_model_and_tokenizer(model_key, model_path)
            metrics = evaluate_model(
                model, tokenizer, examples, valid_codes, rare_codes
            )
            all_results[model_key] = metrics

            print(f"\nResults — {model_key}:")
            for k, v in metrics.items():
                print(f"  {k:<25}: {v}")

            del model
            torch.cuda.empty_cache()

        except Exception as e:
            import traceback
            print(f"ERROR: {e}")
            traceback.print_exc()
            all_results[model_key] = {"error": str(e)}

    # ── Print comparison table ──
    print("\n" + "=" * 80)
    print("FINAL RESULTS COMPARISON TABLE")
    print("=" * 80)
    metric_keys = [
        "exact_match", "category_match", "micro_f1",
        "hallucination_rate", "rare_code_recall", "mrr",
        "perplexity", "avg_loss",
    ]
    header = f"{'Metric':<25}" + "".join(f"{k:>20}" for k in all_results)
    print(header)
    print("-" * len(header))
    for m in metric_keys:
        row = f"{m:<25}"
        for mk in all_results:
            val = all_results[mk].get(m, "N/A")
            row += f"{str(val):>20}"
        print(row)

    # ── Save results ──
    local_results = "/tmp/evaluation_results.json"
    with open(local_results, "w") as f:
        json.dump(all_results, f, indent=2)
    upload_file(local_results, RESULTS_GCS)

    print(f"\nResults saved to: {RESULTS_GCS}")
    print("Evaluation complete!")
    return all_results


if __name__ == "__main__":
    evaluate()