"""Step 1: inspect the dataset column by column.

Usage:
    python lipophilicity/data_check.py path/to/Lipophilicity.csv
    python lipophilicity/data_check.py path/to/Lipophilicity.csv -o report.txt
"""

import argparse
from pathlib import Path

import pandas as pd


TARGET_NAMES = ("exp", "logD", "logd", "label", "y")


def find_target_column(df):
    for name in TARGET_NAMES:
        if name in df.columns:
            return name
    return None


def check_smiles(df):
    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
    except ImportError:
        return "RDKit is not installed; skip SMILES validation."

    smiles_columns = [c for c in df.columns if "smiles" in str(c).lower()]
    if not smiles_columns:
        return "No column name contains 'smiles'; skip SMILES validation."

    col = smiles_columns[0]
    values = df[col].dropna()
    invalid = 0
    examples = []
    for value in values:
        if Chem.MolFromSmiles(str(value)) is None:
            invalid += 1
            if len(examples) < 5:
                examples.append(str(value))

    lines = [
        f"SMILES column: {col}",
        f"  non-empty values: {len(values)}",
        f"  parseable by RDKit: {len(values) - invalid}",
        f"  unparseable: {invalid}",
    ]
    if examples:
        lines.append("  unparseable examples: " + ", ".join(examples))
    return "\n".join(lines)


def describe_numeric(series):
    stats = series.describe()
    q1, q3 = stats.get("25%"), stats.get("75%")
    outlier_count = 0
    if pd.notna(q1) and pd.notna(q3):
        iqr = q3 - q1
        outlier_count = int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())
    lines = [
        f"  min={stats.get('min'):.4g}  max={stats.get('max'):.4g}",
        f"  mean={stats.get('mean'):.4g}  std={stats.get('std'):.4g}",
        f"  25%={q1:.4g}  50%={stats.get('50%'):.4g}  75%={q3:.4g}",
        f"  potential outliers (1.5*IQR rule): {outlier_count}",
    ]
    return lines


def main():
    parser = argparse.ArgumentParser(description="Inspect every column of the lipophilicity CSV.")
    parser.add_argument("csv_path", help="Path to the CSV file to inspect")
    parser.add_argument("-o", "--output", help="Optional path for the text report")
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    df = pd.read_csv(csv_path)

    lines = [
        f"Dataset inspection report",
        f"File: {csv_path}",
        f"Rows: {len(df)}   Columns: {len(df.columns)}",
        f"Duplicate rows: {int(df.duplicated().sum())}",
        f"Columns: {', '.join(str(c) for c in df.columns)}",
        "",
        "=== Every column ===",
    ]

    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        lines.append(
            f"[{col}] dtype={series.dtype}  non-null={len(series) - missing}  "
            f"missing={missing} ({missing / len(series):.1%})  unique={series.nunique(dropna=True)}"
        )
        if pd.api.types.is_numeric_dtype(series):
            lines.extend(describe_numeric(series.dropna()))
        else:
            top = series.dropna().astype(str).value_counts().head(5)
            lines.append("  most frequent values: " + ", ".join(f"{k}({v})" for k, v in top.items()))

    lines.extend(["", "=== Data quality checks ==="])
    for col in ("CMPD_CHEMBLID", "smiles"):
        if col in df.columns:
            lines.append(f"  duplicate values in {col}: {int(df[col].duplicated().sum())}")
    if "exp" in df.columns:
        numeric_exp = pd.to_numeric(df["exp"], errors="coerce")
        bad_exp = df["exp"].notna() & numeric_exp.isna()
        lines.append(f"  non-numeric exp values: {int(bad_exp.sum())}")
        for idx in df.index[bad_exp][:5]:
            lines.append(f"    row {idx + 2}: exp={df.at[idx, 'exp']!r}")
        extreme = numeric_exp.abs() > 10
        lines.append(f"  extreme exp values (abs > 10): {int(extreme.sum())}")
        for idx in df.index[extreme][:5]:
            lines.append(f"    row {idx + 2}: exp={df.at[idx, 'exp']!r}")
    if "smiles" in df.columns:
        lengths = df["smiles"].dropna().astype(str).str.len()
        lines.append(
            f"  SMILES length: min={int(lengths.min())}  max={int(lengths.max())}  mean={lengths.mean():.1f}"
        )

    lines.extend(["", "=== SMILES validation ===", check_smiles(df)])

    target = find_target_column(df)
    lines.extend(["", "=== Target distribution ==="])
    if target is None:
        lines.append("Target column not found. Tried: " + ", ".join(TARGET_NAMES))
    else:
        values = pd.to_numeric(df[target], errors="coerce").dropna()
        lines.append(f"Target column: {target}")
        lines.extend(describe_numeric(values))
        bins = pd.cut(values, bins=10)
        lines.append("  values per bin (10 equal-width bins):")
        for interval, count in bins.value_counts().sort_index().items():
            lines.append(f"    {interval}: {count}")
        lines.append("  NOTE: if this is the test set, these labels must NOT be used for training.")

    report = "\n".join(lines)
    print(report)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")
        print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
