from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )
    return preprocessor


def evaluate_model(name: str, pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = pipeline.predict(X_test)

    if hasattr(pipeline.named_steps["model"], "predict_proba"):
        y_scores = pipeline.predict_proba(X_test)[:, 1]
    else:
        y_scores = pipeline.decision_function(X_test)

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_scores)),
        "classification_report": classification_report(y_test, y_pred, digits=4),
    }
    return metrics


def main() -> None:
    project_root = Path(__file__).resolve().parent
    data_path = project_root / "data" / "Churn_Modelling.csv"
    output_dir = project_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    df = pd.read_csv(data_path)

    target_col = "Exited"
    drop_cols = ["RowNumber", "CustomerId", "Surname"]
    existing_drop_cols = [col for col in drop_cols if col in df.columns]

    X = df.drop(columns=existing_drop_cols + [target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    all_results = []
    trained_pipelines = {}

    for model_name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)
        result = evaluate_model(model_name, pipeline, X_test, y_test)
        all_results.append(result)
        trained_pipelines[model_name] = pipeline

    results_df = pd.DataFrame(all_results).sort_values(by="roc_auc", ascending=False)
    best_model_name = results_df.iloc[0]["model"]
    best_model = trained_pipelines[best_model_name]

    print("\nModel Performance Comparison")
    print("=" * 60)
    for row in results_df.to_dict(orient="records"):
        print(f"Model: {row['model']}")
        print(
            f"Accuracy: {row['accuracy']:.4f} | "
            f"Precision: {row['precision']:.4f} | "
            f"Recall: {row['recall']:.4f} | "
            f"F1: {row['f1']:.4f} | "
            f"ROC-AUC: {row['roc_auc']:.4f}"
        )
        print("-" * 60)

    print("\nDetailed Classification Reports")
    print("=" * 60)
    for row in results_df.to_dict(orient="records"):
        model_name = row["model"]
        report_text = next(r["classification_report"] for r in all_results if r["model"] == model_name)
        print(f"\n{model_name}\n")
        print(report_text)

    results_csv_path = output_dir / "model_comparison.csv"
    results_df.drop(columns=["classification_report"]).to_csv(results_csv_path, index=False)

    reports_json_path = output_dir / "classification_reports.json"
    with reports_json_path.open("w", encoding="utf-8") as f:
        json.dump({r["model"]: r["classification_report"] for r in all_results}, f, indent=2)

    best_model_path = output_dir / "best_churn_model.joblib"
    joblib.dump(best_model, best_model_path)

    summary_path = output_dir / "run_summary.txt"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("Churn Prediction Project Results\n")
        f.write("=" * 40 + "\n")
        f.write(f"Dataset rows: {len(df)}\n")
        f.write(f"Train rows: {len(X_train)}\n")
        f.write(f"Test rows: {len(X_test)}\n\n")

        for r in results_df.to_dict(orient="records"):
            f.write(f"Model: {r['model']}\n")
            f.write(f"Accuracy: {r['accuracy']:.4f}\n")
            f.write(f"Precision: {r['precision']:.4f}\n")
            f.write(f"Recall: {r['recall']:.4f}\n")
            f.write(f"F1: {r['f1']:.4f}\n")
            f.write(f"ROC-AUC: {r['roc_auc']:.4f}\n")
            f.write("-" * 40 + "\n")

        f.write(f"Best model by ROC-AUC: {best_model_name}\n")

    print("Training completed successfully.")
    print(f"Best model: {best_model_name}")
    print(f"Comparison table: {results_csv_path}")
    print(f"Reports: {reports_json_path}")
    print(f"Saved model: {best_model_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
