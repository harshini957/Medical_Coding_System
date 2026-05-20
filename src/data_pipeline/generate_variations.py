import json
import os
import random
import re
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

with open(os.getenv("ICD10_JSON_FILE", "data/raw/icd10_codes_2026.json")) as f:
    ICD10 = json.load(f)

ALL_CODES = list(ICD10.keys())

# ── Gemma chat template ────────────────────────────────────────────────────
def make_example(user_text: str, model_text: str) -> dict:
    return {"text": (
        f"<bos><start_of_turn>user\n"
        f"Assign ICD-10-CM codes: {user_text}<end_of_turn>\n"
        f"<start_of_turn>model\n"
        f"{model_text}<end_of_turn>"
    )}

# ══════════════════════════════════════════════════════════════════════════
# TYPE 1 — Reordered (pure Python, no API)
# ══════════════════════════════════════════════════════════════════════════
def generate_reordered(code: str, description: str) -> dict | None:
    """
    Shuffles meaningful word chunks while keeping medical meaning intact.
    Strategy: split on commas and prepositions, shuffle the chunks.
    """
    words = description.split()
    if len(words) < 4:
        return None

    # Split into chunks at natural boundaries
    # e.g. "Type 2 diabetes mellitus, without complications"
    # → ["Type 2 diabetes mellitus", "without complications"]
    chunks = re.split(r',\s*|\s+(?=with|without|due to|of|in|and|or)\s', description)
    chunks = [c.strip() for c in chunks if c.strip()]

    if len(chunks) < 2:
        # Fall back: shuffle word pairs
        pairs = [words[i:i+2] for i in range(0, len(words)-1, 2)]
        random.shuffle(pairs)
        reordered = " ".join(" ".join(p) for p in pairs)
    else:
        random.shuffle(chunks)
        reordered = ", ".join(chunks)

    if reordered.lower() == description.lower():
        return None

    return make_example(reordered, code)

# ══════════════════════════════════════════════════════════════════════════
# TYPE 2 — Typos (pure Python, no API)
# ══════════════════════════════════════════════════════════════════════════
def inject_typo(word: str) -> str:
    """Injects one realistic medical typing error into a word."""
    if len(word) < 4:
        return word

    typo_type = random.choice(["transpose", "delete", "double", "substitute"])
    pos = random.randint(1, len(word) - 2)

    if typo_type == "transpose":
        # Swap two adjacent characters: "diabetes" → "diabtees"
        w = list(word)
        w[pos], w[pos+1] = w[pos+1], w[pos]
        return "".join(w)
    elif typo_type == "delete":
        # Delete one character: "diabetes" → "diabtes"
        return word[:pos] + word[pos+1:]
    elif typo_type == "double":
        # Double a character: "diabetes" → "diabeetes"
        return word[:pos] + word[pos] + word[pos:]
    else:
        # Substitute adjacent keyboard key
        keyboard_neighbors = {
            'a': 's', 'b': 'v', 'c': 'x', 'd': 's', 'e': 'r',
            'f': 'g', 'g': 'h', 'h': 'j', 'i': 'u', 'j': 'k',
            'k': 'l', 'l': 'k', 'm': 'n', 'n': 'm', 'o': 'p',
            'p': 'o', 'r': 'e', 's': 'a', 't': 'r', 'u': 'y',
            'v': 'b', 'w': 'e', 'x': 'z', 'y': 'u', 'z': 'x'
        }
        char = word[pos].lower()
        replacement = keyboard_neighbors.get(char, char)
        return word[:pos] + replacement + word[pos+1:]

def generate_typos(code: str, description: str) -> dict | None:
    words = description.split()
    n_words = len(words)
    if n_words < 3:
        return None

    # Number of typos based on description length (same as paper)
    n_typos = 1 if n_words < 10 else (2 if n_words < 20 else 4)

    # Only inject typos into words longer than 4 chars (skip short words)
    injectable = [i for i, w in enumerate(words) if len(w) > 4]
    if len(injectable) < n_typos:
        return None

    positions = random.sample(injectable, n_typos)
    result = words.copy()
    for pos in positions:
        result[pos] = inject_typo(result[pos])

    with_typos = " ".join(result)
    if with_typos == description:
        return None

    return make_example(with_typos, code)

# ══════════════════════════════════════════════════════════════════════════
# TYPE 3 — Abbreviations (pure Python, no API)
# ══════════════════════════════════════════════════════════════════════════

# Comprehensive medical abbreviation dictionary
ABBREV_MAP = {
    # Specificity qualifiers
    r'\bunspecified\b': 'unspec.',
    r'\bUnspecified\b': 'Unspec.',
    r'\binitial encounter\b': 'init. enc.',
    r'\bsubsequent encounter\b': 'subseq. enc.',
    r'\bsequela\b': 'seq.',

    # Laterality
    r'\bright\b': 'R.',
    r'\bleft\b': 'L.',
    r'\bbilateral\b': 'bilat.',
    r'\bRight\b': 'R.',
    r'\bLeft\b': 'L.',
    r'\bBilateral\b': 'Bilat.',

    # Common modifiers
    r'\bwithout\b': 'w/o',
    r'\bwith\b': 'w/',
    r'\bWith\b': 'W/',
    r'\bWithout\b': 'W/o',
    r'\bsecondary to\b': '2° to',
    r'\bdue to\b': '2° to',
    r'\bhistory of\b': 'Hx of',
    r'\bHistory of\b': 'Hx of',

    # Anatomy
    r'\bfracture\b': 'fx',
    r'\bFracture\b': 'Fx',
    r'\bdisplaced\b': 'disp.',
    r'\bnondisplaced\b': 'non-disp.',
    r'\bencounter\b': 'enc.',
    r'\bEncounter\b': 'Enc.',

    # Common conditions
    r'\bhypertension\b': 'HTN',
    r'\bHypertension\b': 'HTN',
    r'\bdiabetes mellitus\b': 'DM',
    r'\bDiabetes mellitus\b': 'DM',
    r'\bmyocardial infarction\b': 'MI',
    r'\bpneumonia\b': 'PNA',
    r'\bchronic obstructive pulmonary disease\b': 'COPD',
    r'\burinary tract infection\b': 'UTI',
    r'\bcerebrovascular accident\b': 'CVA',

    # Type qualifiers
    r'\bType 1\b': 'T1',
    r'\bType 2\b': 'T2',
    r'\btype 1\b': 't1',
    r'\btype 2\b': 't2',
}

def generate_abbreviations(code: str, description: str) -> dict | None:
    result = description
    applied = 0

    # Randomly apply a subset of applicable abbreviations
    # (not all at once — keeps it realistic)
    shuffled_patterns = list(ABBREV_MAP.items())
    random.shuffle(shuffled_patterns)

    for pattern, replacement in shuffled_patterns:
        if re.search(pattern, result):
            result = re.sub(pattern, replacement, result)
            applied += 1
            if applied >= 3:   # apply at most 3 substitutions per example
                break

    if applied == 0 or result == description:
        return None

    return make_example(result, code)

# ══════════════════════════════════════════════════════════════════════════
# TYPE 4 — Multi-condition (pure Python, no API)
# ══════════════════════════════════════════════════════════════════════════

# Natural connectors clinicians use when describing multi-morbid patients
CONNECTORS = [
    "{a} with comorbid {b}",
    "{a} and {b}",
    "Patient with {a}, {b}",
    "{a} in the setting of {b}",
    "{a} complicated by {b}",
    "{a} with history of {b}",
    "{a}, {b}, and {c}",
    "Patient with {a}, {b}, and {c}",
    "{a} with {b} and {c}",
]

def generate_multi_condition(codes: list[str]) -> dict | None:
    descriptions = [ICD10.get(c, "") for c in codes]
    if not all(descriptions):
        return None

    n = len(codes)

    if n == 2:
        # Pick a 2-condition connector
        two_connectors = [c for c in CONNECTORS if '{c}' not in c]
        template = random.choice(two_connectors)
        combined = template.format(a=descriptions[0], b=descriptions[1])
    elif n >= 3:
        # Pick a 3-condition connector
        three_connectors = [c for c in CONNECTORS if '{c}' in c]
        template = random.choice(three_connectors)
        combined = template.format(
            a=descriptions[0], b=descriptions[1], c=descriptions[2]
        )
    else:
        return None

    return make_example(combined, ", ".join(codes))

# ══════════════════════════════════════════════════════════════════════════
# TYPE 5 — Embedded sentence (template-based, no API)
# ══════════════════════════════════════════════════════════════════════════

EMBEDDED_TEMPLATES = [
    "Patient presented with {diagnosis} and was admitted for further evaluation.",
    "Assessment reveals {diagnosis} requiring clinical management.",
    "The patient was diagnosed with {diagnosis} on this admission.",
    "Clinical examination consistent with {diagnosis}.",
    "Patient has a known history of {diagnosis}, currently being managed.",
    "Discharge diagnosis includes {diagnosis} as the primary condition.",
    "The patient was treated for {diagnosis} during this encounter.",
    "Evaluation confirmed {diagnosis} requiring appropriate intervention.",
    "Patient reports symptoms consistent with {diagnosis}.",
    "Medical history significant for {diagnosis} as documented.",
]

def generate_embedded(code: str, description: str) -> dict | None:
    template = random.choice(EMBEDDED_TEMPLATES)
    sentence = template.format(diagnosis=description.lower())
    return make_example(sentence, code)

# ══════════════════════════════════════════════════════════════════════════
# MAIN GENERATION LOOP
# ══════════════════════════════════════════════════════════════════════════

VARIATION_FUNCTIONS = {
    "reordered":     generate_reordered,
    "typos":         generate_typos,
    "abbreviations": generate_abbreviations,
    "embedded":      generate_embedded,
}

def generate_variation_dataset(
    variation_type: str,
    n_samples: int,
    output_dir: str,
    dry_run: bool = False,
):
    if dry_run:
        n_samples = 20
        print(f"[DRY RUN] Generating 20 samples for '{variation_type}'")

    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, f"{variation_type}_train.jsonl")
    test_path  = os.path.join(output_dir, f"{variation_type}_test.jsonl")

    # Disjoint train/test code splits
    shuffled = ALL_CODES.copy()
    random.seed(42)
    random.shuffle(shuffled)
    half = len(shuffled) // 2
    splits = {"train": shuffled[:half], "test": shuffled[half:]}

    results = {"train": [], "test": []}

    for split_name, code_pool in splits.items():
        sampled = random.choices(code_pool, k=n_samples)
        skipped = 0

        for code in tqdm(sampled, desc=f"{variation_type} [{split_name}]"):
            description = ICD10.get(code, "")
            if not description:
                skipped += 1
                continue

            if variation_type == "multi_condition":
                n_codes = random.randint(2, 3)
                code_group = random.sample(code_pool, n_codes)
                result = generate_multi_condition(code_group)
            else:
                fn = VARIATION_FUNCTIONS[variation_type]
                result = fn(code, description)

            if result:
                results[split_name].append(result)
            else:
                skipped += 1

        print(f"  {split_name}: {len(results[split_name])} generated, "
              f"{skipped} skipped")

    for split_name, path in [("train", train_path), ("test", test_path)]:
        with open(path, "w", encoding="utf-8") as f:
            for ex in results[split_name]:
                f.write(json.dumps(ex) + "\n")
        print(f"Saved: {path} ({len(results[split_name])} lines)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variation",
        choices=["reordered","typos","abbreviations",
                 "multi_condition","embedded","all"],
        default="all",
    )
    parser.add_argument("--n-samples", type=int, default=10000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR = "data/stage2/variation"
    VARIATIONS = (
        ["reordered","typos","abbreviations","multi_condition","embedded"]
        if args.variation == "all"
        else [args.variation]
    )

    for vtype in VARIATIONS:
        print(f"\n{'='*50}")
        print(f"Generating: {vtype}")
        print(f"{'='*50}")
        generate_variation_dataset(
            variation_type=vtype,
            n_samples=args.n_samples,
            output_dir=OUTPUT_DIR,
            dry_run=args.dry_run,
        )

    print("\nAll done.")