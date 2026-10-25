
from pathlib import Path

import pandas as pd
from multypo import MultiTypoGenerator
import random

# ---------- Configuration ----------
random.seed(42)

INPUT_DIR = Path(".")
OUTPUT_DIR = Path("corrupted")

DATASETS = {
    "train/CSC_train.csv": "response_text",
    "test/CSC_test.csv": "response_text",
    "train/iSarcasmEval_train.csv": "tweet",
    "test/iSarcasmEval_test.csv": "text",
}

RATES = [0.05, 0.10, 0.20]

TYPO_TYPES = {
    "insertion": "insert",
    "deletion": "delete",
    "substitution": "replace",
    "transposition": "transpose",
}

LANGUAGE = "english"

# ---------- Generate datasets ----------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for filename, text_column in DATASETS.items():
    input_path = INPUT_DIR / filename

    if not input_path.exists():
        raise FileNotFoundError(f"Missing input file: {input_path}")

    df = pd.read_csv(input_path)

    if text_column not in df.columns:
        raise ValueError(
            f"Column '{text_column}' not found in {filename}. "
            f"Available columns: {list(df.columns)}"
        )

    print(f"\nProcessing {filename} ({len(df)} rows)")

    # Each output starts from the original CSV.
    original_text = df[text_column].copy()

    for rate in RATES:
        rate_label = int(rate * 100)

        for typo_name, multypo_operation in TYPO_TYPES.items():
            print(f"  {typo_name}, {rate_label}%")

            # Only the selected typo operation is enabled.
            generator = MultiTypoGenerator(
                language=LANGUAGE,
                use_excluding_set=True,
                typo_distribution={
                    "insert": 1.0 if multypo_operation == "insert" else 0.0,
                    "delete": 1.0 if multypo_operation == "delete" else 0.0,
                    "replace": 1.0 if multypo_operation == "replace" else 0.0,
                    "transpose": 1.0 if multypo_operation == "transpose" else 0.0,
                },
            )

            output_df = df.copy()

            # Corrupt every non-null text row.
            output_df[text_column] = original_text.map(
                lambda value: (
                    generator.insert_typos_in_text(
                        str(value),
                        typo_rate=rate,
                    )
                    if pd.notna(value)
                    else value
                )
            )

            output_name = (
                f"{Path(filename).stem}_"
                f"{typo_name}_{rate_label}.csv"
            )
            output_path = OUTPUT_DIR / output_name

            output_df.to_csv(output_path, index=False)

    print(f"  Finished {filename}")

print("\nDone! Generated 48 corrupted CSV files.")
