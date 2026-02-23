"""
Validate Format A output - check sequence structure and label validity
"""
import json
import logging
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/validate.log", mode="a")
    ]
)
log = logging.getLogger(__name__)

INPUT_PATH = "data/processed/format_a_sequences.json"


def validate_schema(path=INPUT_PATH):
    log.info(f"Validating Format A schema: {path}")
    errors = []

    with open(path, "r") as f:
        sequences = json.load(f)

    if len(sequences) == 0:
        errors.append("No sequences found")

    for i, seq in enumerate(sequences):
        if "sequence_ids" not in seq:
            errors.append(f"Row {i}: missing sequence_ids")
        if "label" not in seq:
            errors.append(f"Row {i}: missing label")
        if not isinstance(seq.get("sequence_ids"), list):
            errors.append(f"Row {i}: sequence_ids is not a list")
        if len(seq.get("sequence_ids", [])) == 0:
            errors.append(f"Row {i}: sequence_ids is empty")
        if seq.get("label") not in [0, 1, 2, 3, 4]:
            errors.append(f"Row {i}: invalid label {seq.get('label')}")
        for token in seq.get("sequence_ids", []):
            if not isinstance(token, int):
                errors.append(f"Row {i}: non-integer token {token}")

    if errors:
        for e in errors:
            log.error(f"  {e}")
        return False
    else:
        log.info(f"Validation PASSED — {len(sequences)} sequences all valid")
        return True


if __name__ == "__main__":
    passed = validate_schema()
    print("PASSED" if passed else "FAILED")