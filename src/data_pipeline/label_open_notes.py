import json
import os
import random
import re
from dotenv import load_dotenv
from datasets import load_dataset
from tqdm import tqdm

load_dotenv()

# ── Load ICD-10 lookup for validation ─────────────────────────────────────
with open(os.getenv("ICD10_JSON_FILE", "data/raw/icd10_codes_2026.json")) as f:
    ICD10 = json.load(f)

VALID_CODES = set(ICD10.keys())

# ── Gemma chat template ────────────────────────────────────────────────────
SYSTEM = (
    "You are a medical coding specialist. "
    "Assign accurate ICD-10-CM codes based on clinical documentation."
)

def make_example(note: str, codes: list[str]) -> dict:
    code_str = ", ".join(codes)
    return {"text": (
        f"<bos><start_of_turn>user\n"
        f"Assign ICD-10-CM codes to the following clinical note:\n\n"
        f"{note.strip()}<end_of_turn>\n"
        f"<start_of_turn>model\n"
        f"{code_str}<end_of_turn>"
    )}

# ── ICD-10 code normaliser ─────────────────────────────────────────────────
def normalise_icd_code(raw: str) -> str | None:
    """
    Converts raw ICD code string to decimal format.
    M25562  → M25.562
    M25.562 → M25.562 (already correct)
    Also validates against the known code set.
    """
    # Remove spaces and uppercase
    code = raw.strip().upper().replace(" ", "")

    # Already has decimal — just validate
    if "." in code:
        return code if code in VALID_CODES else None

    # Insert decimal after 3rd character
    if len(code) > 3:
        code = code[:3] + "." + code[3:]

    return code if code in VALID_CODES else None

def parse_codes(raw: str) -> list[str]:
    """Parse one or more ICD codes from a raw string like 'M25562,I10'."""
    # Split on commas, semicolons, or spaces
    parts = re.split(r'[,;\s]+', raw.strip())
    codes = []
    for part in parts:
        normalised = normalise_icd_code(part)
        if normalised:
            codes.append(normalised)
    return codes

# ══════════════════════════════════════════════════════════════════════════
# SOURCE 1: MedSynth — SOAP notes + ICD-10 labels (pre-labeled, no API)
# ══════════════════════════════════════════════════════════════════════════
def process_medsynth(output_path: str, max_seq_length: int = 800):
    """
    MedSynth has 10,240 SOAP-format notes with ICD-10 labels.
    Fields: ' Note', 'Dialogue', 'ICD10', 'ICD10_desc'

    We use the Note field (structured SOAP) as input and ICD10 as the label.
    Notes are long — truncate to max_seq_length chars to stay within 512 tokens.
    """
    print("Loading MedSynth...")
    ds = load_dataset("Ahmad0067/MedSynth", split="train")
    print(f"Loaded {len(ds)} rows")

    examples = []
    skipped = 0

    for row in tqdm(ds, desc="Processing MedSynth"):
        # Note: the column has a leading space in its name
        note = row.get(" Note", "") or row.get("Note", "")
        raw_icd = row.get("ICD10", "")

        if not note or not raw_icd:
            skipped += 1
            continue

        # Parse and validate codes
        codes = parse_codes(str(raw_icd))
        if not codes:
            skipped += 1
            continue

        # Truncate long notes — SOAP notes can be 2000+ chars
        # Keep the Assessment section which is most relevant for coding
        if len(note) > max_seq_length:
            # Try to extract just the Assessment/Plan section
            assessment_match = re.search(
                r'(?:3\.|Assessment|ASSESSMENT)(.*?)(?:4\.|Plan|PLAN|$)',
                note, re.DOTALL | re.IGNORECASE
            )
            if assessment_match:
                note = f"[Clinical Note - Assessment Section]\n{assessment_match.group(1).strip()}"
            else:
                note = note[:max_seq_length] + "..."

        examples.append(make_example(note, codes))

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    print(f"MedSynth: {len(examples)} examples saved | {skipped} skipped")
    print(f"Output: {output_path}")
    return examples


# ══════════════════════════════════════════════════════════════════════════
# SOURCE 2: Medical Transcriptions (MTSamples-style)
# Real clinical transcription notes — no ICD labels, but rich text
# We pair them with codes derived from the note content using keyword matching
# ══════════════════════════════════════════════════════════════════════════

# Simple keyword → ICD-10 mapping for common conditions
# Used to auto-label transcription notes without an API
KEYWORD_ICD_MAP = {
    "knee pain": "M25.561",
    "left knee pain": "M25.562",
    "right knee pain": "M25.561",
    "hypertension": "I10",
    "type 2 diabetes": "E11.9",
    "type 1 diabetes": "E10.9",
    "pneumonia": "J18.9",
    "urinary tract infection": "N39.0",
    "uti": "N39.0",
    "back pain": "M54.5",
    "low back pain": "M54.5",
    "chest pain": "R07.9",
    "shortness of breath": "R06.00",
    "dyspnea": "R06.00",
    "headache": "R51.9",
    "migraine": "G43.909",
    "anxiety": "F41.9",
    "depression": "F32.9",
    "hypothyroidism": "E03.9",
    "hyperthyroidism": "E05.90",
    "asthma": "J45.909",
    "copd": "J44.1",
    "heart failure": "I50.9",
    "atrial fibrillation": "I48.91",
    "stroke": "I63.9",
    "seizure": "R56.9",
    "epilepsy": "G40.909",
    "osteoarthritis": "M19.90",
    "rheumatoid arthritis": "M06.9",
    "gerd": "K21.0",
    "acid reflux": "K21.0",
    "anemia": "D64.9",
    "obesity": "E66.9",
    "chronic kidney disease": "N18.9",
    "ckd": "N18.9",
}

def label_by_keywords(note_text: str) -> list[str]:
    """Auto-label a clinical note using keyword matching."""
    text_lower = note_text.lower()
    found_codes = []
    seen = set()

    for keyword, code in KEYWORD_ICD_MAP.items():
        if keyword in text_lower and code not in seen:
            if code in VALID_CODES:
                found_codes.append(code)
                seen.add(code)

    return found_codes

def process_medical_transcriptions(output_path: str):
    """
    rungalileo/medical_transcription — real clinical transcription notes.
    No ICD labels — we auto-label using keyword matching.
    Only keep examples where we can confidently assign at least one code.
    """
    print("\nLoading medical transcriptions...")
    try:
        ds = load_dataset("rungalileo/medical_transcription", split="train")
        print(f"Loaded {len(ds)} rows")
        print(f"Fields: {ds.column_names}")
    except Exception as e:
        print(f"Could not load medical_transcription: {e}")
        print("Skipping this source — MedSynth is sufficient.")
        return []

    examples = []
    skipped = 0

    for row in tqdm(ds, desc="Processing transcriptions"):
        # Field name varies — try common names
        note = (row.get("transcription") or
                row.get("text") or
                row.get("note") or "")

        if not note or len(note) < 50:
            skipped += 1
            continue

        codes = label_by_keywords(note)
        if not codes:
            skipped += 1
            continue

        # Truncate
        note_truncated = note[:800] + ("..." if len(note) > 800 else "")
        examples.append(make_example(note_truncated, codes))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    print(f"Transcriptions: {len(examples)} examples saved | {skipped} skipped")
    print(f"Output: {output_path}")
    return examples


# ══════════════════════════════════════════════════════════════════════════
# BUILD FINAL STAGE 2 DATASET
# ══════════════════════════════════════════════════════════════════════════
def build_stage2_dataset(
    medsynth_path: str,
    transcription_path: str,
    variation_dir: str,
    output_train: str,
    output_val: str,
    val_split: float = 0.05,
    seed: int = 42,
):
    """
    Merges all Stage 2 sources into one train.jsonl and val.jsonl:
    - MedSynth notes
    - Medical transcriptions (if available)
    - All 5 variation types (train splits only)
    """
    print("\n" + "="*50)
    print("Building final Stage 2 dataset")
    print("="*50)

    all_examples = []

    # Load MedSynth
    with open(medsynth_path, encoding="utf-8") as f:
        medsynth_examples = [json.loads(l) for l in f]
    print(f"MedSynth examples:        {len(medsynth_examples):>7,}")
    all_examples.extend(medsynth_examples)

    # Load transcriptions if they exist
    if os.path.exists(transcription_path):
        with open(transcription_path, encoding="utf-8") as f:
            transcription_examples = [json.loads(l) for l in f]
        print(f"Transcription examples:   {len(transcription_examples):>7,}")
        all_examples.extend(transcription_examples)

    # Load all variation train splits
    variation_types = [
        "reordered", "typos", "abbreviations",
        "multi_condition", "embedded"
    ]
    variation_total = 0
    for vtype in variation_types:
        path = os.path.join(variation_dir, f"{vtype}_train.jsonl")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                examples = [json.loads(l) for l in f]
            print(f"{vtype:25s} examples: {len(examples):>7,}")
            all_examples.extend(examples)
            variation_total += len(examples)

    print(f"\nTotal before split:       {len(all_examples):>7,}")

    # Shuffle and split
    random.seed(seed)
    random.shuffle(all_examples)
    split_idx = int(len(all_examples) * (1 - val_split))
    train_examples = all_examples[:split_idx]
    val_examples   = all_examples[split_idx:]

    # Save
    os.makedirs(os.path.dirname(output_train), exist_ok=True)
    with open(output_train, "w", encoding="utf-8") as f:
        for ex in train_examples:
            f.write(json.dumps(ex) + "\n")

    with open(output_val, "w", encoding="utf-8") as f:
        for ex in val_examples:
            f.write(json.dumps(ex) + "\n")

    print(f"\nTrain: {len(train_examples):,} → {output_train}")
    print(f"Val:   {len(val_examples):,} → {output_val}")
    return train_examples, val_examples


if __name__ == "__main__":
    # Output paths
    MEDSYNTH_OUT     = "data/stage2/open_notes/medsynth.jsonl"
    TRANSCRIPTION_OUT = "data/stage2/open_notes/transcriptions.jsonl"
    VARIATION_DIR    = "data/stage2/variation"
    STAGE2_TRAIN     = os.getenv("STAGE2_TRAIN_FILE", "data/stage2/train.jsonl")
    STAGE2_VAL       = os.getenv("STAGE2_VAL_FILE",   "data/stage2/val.jsonl")

    # Step 1: Process MedSynth (no API needed)
    process_medsynth(MEDSYNTH_OUT)

    # Step 2: Process medical transcriptions (no API needed)
    process_medical_transcriptions(TRANSCRIPTION_OUT)

    # Step 3: Merge everything into final Stage 2 dataset
    build_stage2_dataset(
        medsynth_path=MEDSYNTH_OUT,
        transcription_path=TRANSCRIPTION_OUT,
        variation_dir=VARIATION_DIR,
        output_train=STAGE2_TRAIN,
        output_val=STAGE2_VAL,
    )