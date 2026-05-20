"""
app.py — FastAPI serving for the Medical Coding LLM

Endpoints:
  GET  /health          — health check (returns immediately)
  GET  /info            — model info
  POST /predict         — predict ICD-10 code from clinical text
  POST /predict/batch   — predict multiple codes at once

Model loads from GCS in a background thread after server starts.
Health check returns healthy immediately so Vertex AI doesn't timeout.
"""

import os
import re
import json
import math
import time
import torch
import logging
import warnings
import threading
from typing import List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── Config ────────────────────────────────────────────────────────────────
GCS_BUCKET      = os.getenv("GCS_BUCKET", "gs://medical-coding-llm-finetuning-496014")
MODEL_PATH      = os.getenv("MODEL_PATH", f"{GCS_BUCKET}/models/stage2_merged")
ICD10_PATH      = os.getenv("ICD10_PATH", f"{GCS_BUCKET}/data/raw/icd10_codes_2026.json")
HF_TOKEN        = os.getenv("HF_TOKEN")
LOCAL_MODEL     = "/tmp/stage2_merged"
LOCAL_ICD10     = "/tmp/icd10_codes_2026.json"
MAX_NEW_TOKENS  = int(os.getenv("MAX_NEW_TOKENS", "20"))
MODEL_LOAD_TIMEOUT = 600  # seconds to wait for model before rejecting requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Global model state ─────────────────────────────────────────────────────
model_state = {
    "model":       None,
    "tokenizer":   None,
    "icd10_db":    None,
    "loaded_at":   None,
    "load_error":  None,
    "loading":     False,
}


# ── GCS helpers ───────────────────────────────────────────────────────────

def download_from_gcs(gcs_path: str, local_dir: str):
    from google.cloud import storage
    os.makedirs(local_dir, exist_ok=True)
    path        = gcs_path.replace("gs://", "")
    bucket_name = path.split("/")[0]
    prefix      = "/".join(path.split("/")[1:])
    client      = storage.Client()
    blobs       = list(client.list_blobs(bucket_name, prefix=prefix))
    logger.info(f"Downloading {len(blobs)} files from {gcs_path}")
    for blob in blobs:
        relative = blob.name[len(prefix):].lstrip("/")
        if not relative:
            continue
        local_file = os.path.join(local_dir, relative)
        os.makedirs(os.path.dirname(local_file), exist_ok=True)
        blob.download_to_filename(local_file)
    logger.info(f"Download complete → {local_dir}")

def download_file_from_gcs(gcs_path: str, local_path: str):
    from google.cloud import storage
    path        = gcs_path.replace("gs://", "")
    bucket_name = path.split("/")[0]
    blob_name   = "/".join(path.split("/")[1:])
    storage.Client().bucket(bucket_name).blob(blob_name).download_to_filename(local_path)


# ── ICD-10 validator ──────────────────────────────────────────────────────

def load_icd10_db() -> dict:
    if not os.path.exists(LOCAL_ICD10):
        logger.info("Downloading ICD-10 database...")
        download_file_from_gcs(ICD10_PATH, LOCAL_ICD10)
    with open(LOCAL_ICD10) as f:
        return json.load(f)

def validate_icd_code(code: str, icd10_db: dict) -> dict:
    code = code.upper().strip()
    if code in icd10_db:
        return {"valid": True, "code": code, "description": icd10_db[code]}
    base = re.match(r'^([A-Z]\d{2}\.?\d*)', code)
    if base and base.group(1) in icd10_db:
        return {
            "valid": True,
            "code":  base.group(1),
            "description": icd10_db[base.group(1)],
        }
    return {"valid": False, "code": code, "description": None}

def extract_icd_code(text: str) -> str:
    text = re.sub(r'<[^>]+>', '', text).strip()
    if not text:
        return ""
    m = re.match(r'^([A-Z]\d{2}\.?\w*)', text.upper())
    if m:
        return m.group(1)
    matches = re.findall(r'[A-Z]\d{2}\.?\w*', text.upper())
    return matches[0] if matches else (text.split()[0].upper() if text.split() else "")


# ── Model loader (runs in background thread) ──────────────────────────────

def _load_model_worker():
    """Loads model in background so health check passes immediately."""
    model_state["loading"] = True
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not os.path.exists(LOCAL_MODEL) or not os.listdir(LOCAL_MODEL):
            logger.info(f"Downloading model from {MODEL_PATH} ...")
            download_from_gcs(MODEL_PATH, LOCAL_MODEL)

        logger.info("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            LOCAL_MODEL, token=HF_TOKEN, use_fast=True
        )
        tokenizer.pad_token = tokenizer.eos_token

        logger.info("Loading model weights...")
        device_map = "auto" if torch.cuda.is_available() else "cpu"
        dtype      = torch.float16 if torch.cuda.is_available() else torch.float32

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = AutoModelForCausalLM.from_pretrained(
                LOCAL_MODEL,
                dtype=dtype,
                device_map=device_map,
                token=HF_TOKEN,
            )
        model.eval()
        logger.info(f"Model loaded: {model.num_parameters():,} params")

        model_state["model"]     = model
        model_state["tokenizer"] = tokenizer
        model_state["icd10_db"]  = load_icd10_db()
        model_state["loaded_at"] = time.time()
        logger.info("All resources loaded. Ready to serve predictions.")

    except Exception as e:
        logger.error(f"Model loading failed: {e}")
        model_state["load_error"] = str(e)
    finally:
        model_state["loading"] = False


# ── Lifespan ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Start model loading in background thread
    # Server starts immediately so Vertex AI health check passes
    thread = threading.Thread(target=_load_model_worker, daemon=True)
    thread.start()
    logger.info("Server started. Model loading in background thread...")
    yield
    logger.info("Shutting down.")


# ── FastAPI app ───────────────────────────────────────────────────────────

app = FastAPI(
    title="Medical Coding LLM API",
    description=(
        "Assign ICD-10-CM codes to clinical descriptions "
        "using fine-tuned Gemma 3 4B (QLoRA, two-stage training)"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response schemas ────────────────────────────────────────────

class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        description="Clinical description or note to assign ICD-10 code",
        min_length=3,
        max_length=2000,
    )

class PredictResponse(BaseModel):
    input_text:       str
    predicted_code:   str
    description:      Optional[str] = None
    valid_code:       bool
    confidence_proxy: float
    latency_ms:       float

class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=20)

class BatchPredictResponse(BaseModel):
    predictions:      List[PredictResponse]
    total_latency_ms: float


# ── Prediction helper ─────────────────────────────────────────────────────

def predict_single(text: str) -> dict:
    model     = model_state["model"]
    tokenizer = model_state["tokenizer"]
    icd10_db  = model_state["icd10_db"]

    if model is None:
        raise RuntimeError("Model not loaded yet")

    t0 = time.time()

    prompt = (
        f"<bos><start_of_turn>user\n"
        f"Assign ICD-10-CM code for: {text}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )

    inputs    = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
    input_ids = inputs["input_ids"].to(model.device)
    input_len = input_ids.shape[1]

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )

    new_ids    = outputs.sequences[0][input_len:]
    decoded    = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    code       = extract_icd_code(decoded)

    confidence = 0.0
    if outputs.scores:
        probs      = torch.softmax(outputs.scores[0][0], dim=-1)
        pred_tok   = outputs.sequences[0][input_len]
        confidence = float(probs[pred_tok].item())

    validation = validate_icd_code(code, icd10_db)
    latency_ms = (time.time() - t0) * 1000

    return {
        "input_text":       text,
        "predicted_code":   validation.get("code", code),
        "description":      validation.get("description"),
        "valid_code":       validation["valid"],
        "confidence_proxy": round(confidence, 4),
        "latency_ms":       round(latency_ms, 2),
    }


# ── Helper to wait for model ───────────────────────────────────────────────

def wait_for_model(timeout: int = MODEL_LOAD_TIMEOUT):
    """Block until model is loaded or timeout."""
    start = time.time()
    while model_state["model"] is None:
        if model_state["load_error"]:
            raise HTTPException(
                status_code=503,
                detail=f"Model loading failed: {model_state['load_error']}"
            )
        if time.time() - start > timeout:
            raise HTTPException(
                status_code=503,
                detail="Model still loading, please retry in a moment"
            )
        time.sleep(5)


# ── Endpoints ─────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """
    Health check — returns 200 immediately even while model is loading.
    Vertex AI uses this to determine if the container is alive.
    """
    return {
        "status":       "healthy",
        "model_loaded": model_state["model"] is not None,
        "loading":      model_state["loading"],
        "gpu":          torch.cuda.is_available(),
        "load_error":   model_state["load_error"],
    }

@app.get("/info")
def info():
    icd10_db = model_state["icd10_db"] or {}
    return {
        "model_path":     MODEL_PATH,
        "model_loaded":   model_state["model"] is not None,
        "icd10_codes":    len(icd10_db),
        "max_new_tokens": MAX_NEW_TOKENS,
        "device":         "cuda" if torch.cuda.is_available() else "cpu",
        "loaded_at":      model_state["loaded_at"],
    }

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    wait_for_model()
    try:
        result = predict_single(request.text)
        return PredictResponse(**result)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(request: BatchPredictRequest):
    wait_for_model()
    t0          = time.time()
    predictions = []
    for text in request.texts:
        try:
            result = predict_single(text)
            predictions.append(PredictResponse(**result))
        except Exception as e:
            predictions.append(PredictResponse(
                input_text=text,
                predicted_code="ERROR",
                description=None,
                valid_code=False,
                confidence_proxy=0.0,
                latency_ms=0.0,
            ))
    return BatchPredictResponse(
        predictions=predictions,
        total_latency_ms=round((time.time() - t0) * 1000, 2),
    )

@app.get("/")
def root():
    return {
        "message": "Medical Coding LLM API — Gemma 3 4B fine-tuned on ICD-10-CM",
        "docs":    "/docs",
        "health":  "/health",
        "predict": "POST /predict",
        "batch":   "POST /predict/batch",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8080)),
        log_level="info",
    )