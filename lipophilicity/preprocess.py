"""Clean the raw CSV and create reproducible scaffold splits.

Usage:
    python preprocess.py
    python preprocess.py --input data/Lipophilicity.csv --output data/cleaned.csv
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

SEED = 42
MAX_SMILES_LENGTH = 500
MAX_ABS_EXP = 10.0
VALID_RATIO = 0.2


def clean_dataframe(df):
    """Drop invalid rows, canonicalize SMILES, and collapse conflicting duplicates."""
    stats = {"raw_rows": len(df)}
    work = df.copy()

    numeric_exp = pd.to_numeric(work["exp"], errors="coerce")
    bad_exp = numeric_exp.isna()
    stats["dropped_bad_exp"] = int(bad_exp.sum())
    work = work.loc[~bad_exp].copy()
    work["exp"] = numeric_exp.loc[~bad_exp]

    extreme = work["exp"].abs() > MAX_ABS_EXP
    stats["dropped_extreme_exp"] = int(extreme.sum())
    work = work.loc[~extreme].copy()

    missing_smiles = work["smiles"].isna()
    stats["dropped_missing_smiles"] = int(missing_smiles.sum())
    work = work.loc[~missing_smiles].copy()

    too_long = work["smiles"].astype(str).str.len() > MAX_SMILES_LENGTH
    stats["dropped_too_long_smiles"] = int(too_long.sum())
    work = work.loc[~too_long].copy()

    mols = [Chem.MolFromSmiles(str(s)) for s in work["smiles"]]
    invalid_smiles = np.array([m is None for m in mols])
    stats["dropped_invalid_smiles"] = int(invalid_smiles.sum())
    work = work.loc[~invalid_smiles].copy()
    mols = [m for m, bad in zip(mols, invalid_smiles) if not bad]

    work["canonical_smiles"] = [Chem.MolToSmiles(m) for m in mols]
    work["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]
    work["exp_rounded"] = work["exp"].round(4)

    grouped = work.groupby("canonical_smiles", sort=False)
    conflict_sizes = grouped["exp_rounded"].nunique()
    conflicting = set(conflict_sizes[conflict_sizes > 1].index)
    stats["dropped_conflicting_labels"] = int(
        work["canonical_smiles"].isin(conflicting).sum()
    )
    work = work.loc[~work["canonical_smiles"].isin(conflicting)].copy()
    work = work.drop_duplicates(subset=["canonical_smiles"], keep="first")
    work = work.drop(columns=["exp_rounded"])
    work = work.reset_index(drop=True)
    stats["clean_rows"] = len(work)
    stats["unique_scaffolds"] = int(work["scaffold"].nunique())
    return work, stats


def scaffold_split(df, valid_ratio=VALID_RATIO, seed=SEED):
    """Assign whole Murcko scaffold groups to train or validation, never both."""
    groups = defaultdict(list)
    for idx, scaffold in zip(df.index, df["scaffold"]):
        groups[scaffold].append(idx)

    group_list = list(groups.values())
    random.Random(seed).shuffle(group_list)

    target_valid = max(1, int(len(df) * valid_ratio))
    valid_idx = []
    for group in group_list:
        if len(valid_idx) >= target_valid:
            break
        valid_idx.extend(group)

    valid_set = set(valid_idx)
    train_idx = [i for i in df.index if i not in valid_set]
    split = np.array(["train"] * len(df), dtype=object)
    split[list(valid_set)] = "valid"
    return sorted(train_idx), sorted(valid_idx), split


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=here / "data" / "Lipophilicity.csv")
    parser.add_argument("--output", default=here / "data" / "cleaned.csv")
    parser.add_argument("--stats", default=here / "reports" / "cleaning_stats.json")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    cleaned, stats = clean_dataframe(df)
    train_idx, valid_idx, split = scaffold_split(cleaned)
    cleaned["split"] = split

    stats["train_rows"] = len(train_idx)
    stats["valid_rows"] = len(valid_idx)
    stats["train_scaffolds"] = int(cleaned.loc[cleaned["split"] == "train", "scaffold"].nunique())
    stats["valid_scaffolds"] = int(cleaned.loc[cleaned["split"] == "valid", "scaffold"].nunique())

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output, index=False, encoding="utf-8")

    stats_path = Path(args.stats)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nCleaned data saved to: {output}")
    print(f"Statistics saved to: {stats_path}")


if __name__ == "__main__":
    main()
