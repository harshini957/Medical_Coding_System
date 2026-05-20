import json
import os
import random
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = (
    "You are a medical coding specialist. "
    "Assign accurate ICD-10-CM codes based on clinical descriptions."
)

def format_desc_to_code(code: str, description: str) -> str:
    """
    Direction 1: description → code
    The primary task — given a clinical description, output the correct code.
    """
    return (
        f"<bos><start_of_turn>user\n"
        f"Assign the ICD-10-CM code for: {description}<end_of_turn>\n"
        f"<start_of_turn>model\n"
        f"{code}<end_of_turn>"
    )

def format_code_to_desc(code: str, description: str) -> str:
    """
    Direction 2: code → description
    Teaches the model the full ontology — what each code means.
    Helps multi-condition tasks where the model needs to understand code families.
    """
    return (
        f"<bos><start_of_turn>user\n"
        f"What does ICD-10-CM code {code} mean?<end_of_turn>\n"
        f"<start_of_turn>model\n"
        f"{description}<end_of_turn>"
    )

def build_stage1_dataset(
    icd_json_path: str,
    train_output: str,
    val_output: str,
    val_split: float = 0.05,
    seed: int = 42,
):
    # Load parsed ICD-10 codes
    with open(icd_json_path, "r", encoding="utf-8") as f:
        icd_codes = json.load(f)

    print(f"Loaded {len(icd_codes):,} ICD-10-CM codes")

    # Build bidirectional pairs
    all_examples = []
    for code, description in icd_codes.items():
        if not code or not description:
            continue
        all_examples.append({"text": format_desc_to_code(code, description)})
        all_examples.append({"text": format_code_to_desc(code, description)})

    print(f"Built {len(all_examples):,} training pairs (bidirectional)")

    # Shuffle with fixed seed for reproducibility
    random.seed(seed)
    random.shuffle(all_examples)

    # Split into train / val
    split_idx = int(len(all_examples) * (1 - val_split))
    train_examples = all_examples[:split_idx]
    val_examples   = all_examples[split_idx:]

    # Save as JSONL
    os.makedirs(os.path.dirname(train_output), exist_ok=True)
    os.makedirs(os.path.dirname(val_output),   exist_ok=True)

    with open(train_output, "w", encoding="utf-8") as f:
        for ex in train_examples:
            f.write(json.dumps(ex) + "\n")

    with open(val_output, "w", encoding="utf-8") as f:
        for ex in val_examples:
            f.write(json.dumps(ex) + "\n")

    print(f"Train: {len(train_examples):,} examples → {train_output}")
    print(f"Val:   {len(val_examples):,} examples  → {val_output}")

    return train_examples, val_examples


def validate_output(train_path: str):
    """
    Opens 5 random lines and prints them so you can visually confirm
    the Gemma chat template is correctly formatted before training.
    """
    with open(train_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    samples = random.sample(lines, 5)
    print("\n--- 5 random training examples (visual check) ---")
    for i, line in enumerate(samples, 1):
        ex = json.loads(line)
        print(f"\n[{i}] {ex['text'][:180]}...")
    print("\nCheck: starts with <bos><start_of_turn>user")
    print("Check: contains <end_of_turn>")
    print("Check: contains <start_of_turn>model")


if __name__ == "__main__":
    ICD_JSON   = os.getenv("ICD10_JSON_FILE",   "data/raw/icd10_codes_2026.json")
    TRAIN_OUT  = os.getenv("STAGE1_TRAIN_FILE", "data/stage1/train.jsonl")
    VAL_OUT    = os.getenv("STAGE1_VAL_FILE",   "data/stage1/val.jsonl")

    build_stage1_dataset(
        icd_json_path=ICD_JSON,
        train_output=TRAIN_OUT,
        val_output=VAL_OUT,
    )

    validate_output(TRAIN_OUT)