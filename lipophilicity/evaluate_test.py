"""Inference script for the labeled test.csv supplied by the instructor.

Usage:
    python evaluate_test.py path/to/test.csv
    python evaluate_test.py path/to/test.csv --output reports/test_report.txt
"""

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from features import smiles_to_conjoint_features, smiles_to_features
from preprocess import clean_dataframe
from train_baseline import evaluate


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_csv", help="Labeled CSV with the same columns as the training data")
    parser.add_argument("--model", default=here / "models" / "improved_conjoint.joblib")
    parser.add_argument("--features", choices=["conjoint", "descriptors"], default="conjoint")
    parser.add_argument("--output", default=here / "reports" / "test_report.txt")
    args = parser.parse_args()

    raw = pd.read_csv(args.test_csv)
    cleaned, stats = clean_dataframe(raw)
    to_features = (
        smiles_to_conjoint_features
        if args.features == "conjoint"
        else smiles_to_features
    )
    X, feature_names = to_features(cleaned["canonical_smiles"])
    y_true = cleaned["exp"].to_numpy(dtype=float)

    model = joblib.load(args.model)
    y_pred = model.predict(X)
    scores = evaluate(y_true, y_pred)

    lines = [
        "Test set inspection report",
        f"File: {args.test_csv}",
        f"Model: {args.model}",
        f"Features: {len(feature_names)} ({args.features} representation)",
        f"Rows in file: {len(raw)}   Rows used after cleaning: {len(cleaned)}",
        "Rows dropped during cleaning: " + ", ".join(
            f"{k}={v}" for k, v in stats.items() if k.startswith("dropped_")
        ),
        "",
        f"RMSE={scores['RMSE']:.4f}  MAE={scores['MAE']:.4f}  R2={scores['R2']:.4f}",
        "",
        "First 20 predictions (true vs predicted):",
    ]

    details = pd.DataFrame(
        {
            "compound_id": cleaned["CMPD_CHEMBLID"],
            "smiles": cleaned["canonical_smiles"].astype(str).str.slice(0, 60),
            "true_exp": y_true,
            "predicted_exp": y_pred,
            "error": y_pred - y_true,
        }
    )
    for _, row in details.head(20).iterrows():
        lines.append(
            f"  {row['compound_id']}: true={row['true_exp']:.3f}  "
            f"pred={row['predicted_exp']:.3f}  error={row['error']:+.3f}"
        )

    lines.extend(
        [
            "",
            "NOTE: test labels are used only for this evaluation, never for training.",
            "Lower RMSE/MAE and higher R2 are better.",
        ]
    )

    report = "\n".join(lines)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")

    predictions_path = output.parent / "test_predictions.csv"
    details.to_csv(predictions_path, index=False, encoding="utf-8")

    plot_path = output.parent / "test_predictions.png"
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=12, alpha=0.5)
    limits = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(limits, limits, "r--", linewidth=1)
    ax.set_xlabel("True logD")
    ax.set_ylabel("Predicted logD")
    ax.set_title("Test set: predicted vs true")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(report)
    print(f"\nReport saved to: {output}")
    print(f"Predictions saved to: {predictions_path}")
    print(f"Plot saved to: {plot_path}")


if __name__ == "__main__":
    main()
