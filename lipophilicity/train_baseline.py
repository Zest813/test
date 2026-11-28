"""Train baseline models on RDKit descriptors and report scaffold-split scores.

Usage:
    python train_baseline.py
    python train_baseline.py --data data/cleaned.csv --output reports/baseline_report.txt
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import smiles_to_features

SEED = 42


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate(y_true, y_pred):
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=here / "data" / "cleaned.csv")
    parser.add_argument("--output", default=here / "reports" / "baseline_report.txt")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    valid_df = df[df["split"] == "valid"].reset_index(drop=True)

    X_train, names = smiles_to_features(train_df["canonical_smiles"])
    X_valid, _ = smiles_to_features(valid_df["canonical_smiles"])
    y_train = train_df["exp"].to_numpy(dtype=float)
    y_valid = valid_df["exp"].to_numpy(dtype=float)

    models = {
        "mean predictor (trivial baseline)": DummyRegressor(strategy="mean"),
        "linear regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()
        ),
        "random forest": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            RandomForestRegressor(
                n_estimators=300, random_state=SEED, n_jobs=-1
            ),
        ),
    }

    lines = [
        "Baseline model report",
        f"Features: {len(names)} RDKit molecular descriptors",
        f"Train rows: {len(train_df)}   Validation rows: {len(valid_df)}",
        "Split: Bemis-Murcko scaffold split (no scaffold appears in both sets)",
        "",
    ]

    saved = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_valid)
        scores = evaluate(y_valid, pred)
        lines.append(f"[{name}]")
        lines.append(
            f"  RMSE={scores['RMSE']:.4f}  MAE={scores['MAE']:.4f}  R2={scores['R2']:.4f}"
        )
        if not name.startswith("mean predictor"):
            saved.append((scores["RMSE"], name, model))

    best_rmse, best_name, best_model = min(saved, key=lambda item: item[0])
    model_path = here / "models" / "random_forest.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)

    lines.extend(
        [
            "",
            "Lower RMSE/MAE and higher R2 are better.",
            "The mean predictor is the reference any useful model must beat.",
            f"Best model: {best_name} (validation RMSE={best_rmse:.4f})",
            f"Saved to: {model_path}",
        ]
    )

    report = "\n".join(lines)
    print(report)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(f"\nReport saved to: {output}")


if __name__ == "__main__":
    main()
