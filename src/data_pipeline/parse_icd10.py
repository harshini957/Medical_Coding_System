import json
import os
from dotenv import load_dotenv

load_dotenv()

def parse_icd10_codes(input_path: str, output_path: str) -> dict:
    """
    Parses the CMS fixed-width ICD-10-CM order file into a clean JSON dict.

    File format (each line is fixed-width):
      cols 0-4:   order number
      cols 6-12:  raw code (no decimal, e.g. I2109)
      col  14:    valid billing flag (1 = billable, 0 = header only)
      cols 15-75: short description
      cols 76+:   long description
    """
    icd_codes = {}
    skipped = 0

    with open(input_path, "r", encoding="latin-1") as f:
        for line in f:
            if len(line) < 77:
                continue

            valid_flag = line[14].strip()
            if valid_flag != "1":       # skip category headers
                skipped += 1
                continue

            raw_code  = line[6:13].strip()   # e.g. "I2109"
            long_desc = line[76:].strip()     # e.g. "ST elevation MI of other coronary artery"

            if not raw_code or not long_desc:
                continue

            # Insert decimal point after first 3 characters
            # I2109  -> I21.09
            # E1165  -> E11.65
            # J189   -> J18.9
            # Z87891 -> Z87.891
            if len(raw_code) > 3:
                code = raw_code[:3] + "." + raw_code[3:]
            else:
                code = raw_code

            icd_codes[code] = long_desc

    # Save to JSON
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(icd_codes, f, indent=2, ensure_ascii=False)

    print(f"Parsed {len(icd_codes):,} valid ICD-10-CM codes")
    print(f"Skipped {skipped:,} header/non-billable rows")
    print(f"Saved to {output_path}")
    return icd_codes


def validate_sample(icd_codes: dict):
    """Print 10 random entries to visually confirm parsing is correct."""
    import random
    samples = random.sample(list(icd_codes.items()), 10)
    print("\n--- 10 random entries (visual check) ---")
    for code, desc in samples:
        print(f"  {code:10s} → {desc}")


if __name__ == "__main__":
    INPUT  = os.getenv("ICD10_RAW_FILE",  "data/raw/icd10cm-order-2026.txt")
    OUTPUT = os.getenv("ICD10_JSON_FILE", "data/raw/icd10_codes_2026.json")

    print(f"Reading from: {INPUT}")
    codes = parse_icd10_codes(INPUT, OUTPUT)
    validate_sample(codes)