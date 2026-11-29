"""Literature-inspired experiment: conjoint fingerprints for logD prediction.

Idea from Xie et al., Front Pharmacol 2020, DOI 10.3389/fphar.2020.606668:
combine two complementary fingerprints (MACCS keys + ECFP) instead of using one.

Usage:
    python train_improved.py
    python train_improved.py --output reports/improved_report.txt
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import (
    smiles_to_conjoint_features,
    smiles_to_features,
    smiles_to_fingerprint_features,
)
from train_baseline import evaluate

SEED = 42


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
    )


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=here / "data" / "cleaned.csv")
    parser.add_argument("--output", default=here / "reports" / "improved_report.txt")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    valid_df = df[df["split"] == "valid"].reset_index(drop=True)
    y_train = train_df["exp"].to_numpy(dtype=float)
    y_valid = valid_df["exp"].to_numpy(dtype=float)

    train_smiles = train_df["canonical_smiles"]
    valid_smiles = valid_df["canonical_smiles"]

    representations = {
        "descriptors only (baseline)": (
            smiles_to_features(train_smiles),
            smiles_to_features(valid_smiles),
        ),
        "MACCS keys only": (
            smiles_to_fingerprint_features(train_smiles, use_maccs=True, use_ecfp=False),
            smiles_to_fingerprint_features(valid_smiles, use_maccs=True, use_ecfp=False),
        ),
        "ECFP4 only": (
            smiles_to_fingerprint_features(train_smiles, use_maccs=False, use_ecfp=True),
            smiles_to_fingerprint_features(valid_smiles, use_maccs=False, use_ecfp=True),
        ),
        "conjoint MACCS+ECFP": (
            smiles_to_fingerprint_features(train_smiles),
            smiles_to_fingerprint_features(valid_smiles),
        ),
        "descriptors + conjoint": (
            smiles_to_conjoint_features(train_smiles),
            smiles_to_conjoint_features(valid_smiles),
        ),
    }

    lines = [
        "Literature-inspired improvement report",
        "Reference: Xie et al., Front Pharmacol 2020, DOI 10.3389/fphar.2020.606668",
        "Idea: concatenate complementary MACCS and ECFP4 fingerprints.",
        f"Train rows: {len(train_df)}   Validation rows: {len(valid_df)}",
        "Split: the same scaffold split used by the baseline models.",
        "",
    ]

    results = {}
    trained_models = {}
    for name, ((X_train, train_names), (X_valid, _)) in representations.items():
        model = make_model()
        model.fit(X_train, y_train)
        pred = model.predict(X_valid)
        scores = evaluate(y_valid, pred)
        results[name] = scores
        trained_models[name] = model
        lines.append(f"[{name}] features={len(train_names)}")
        lines.append(
            f"  RMSE={scores['RMSE']:.4f}  MAE={scores['MAE']:.4f}  R2={scores['R2']:.4f}"
        )

    base = results["descriptors only (baseline)"]["RMSE"]
    best_name = min(results, key=lambda k: results[k]["RMSE"])
    model_path = here / "models" / "improved_conjoint.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(trained_models[best_name], model_path)

    lines.extend(
        [
            "",
            f"Baseline descriptors-only RMSE: {base:.4f}",
            f"Best representation: {best_name} (RMSE={results[best_name]['RMSE']:.4f})",
            f"Best model saved to: {model_path}",
            "Lower RMSE/MAE and higher R2 are better.",
        ]
    )

    report = "\n".join(lines)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nReport saved to: {output}")


if __name__ == "__main__":
    main()
