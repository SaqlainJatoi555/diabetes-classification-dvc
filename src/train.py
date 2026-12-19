"""Step 2: train 3 classifiers on SMOTE-balanced train data, evaluate on the untouched test set."""
import json
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

PROC = Path("data/processed")
MODELS = Path("models")
REPORTS = Path("reports")


def main() -> None:
    params = yaml.safe_load(open("params.yaml"))
    target = params["data"]["target"]
    train = pd.read_csv(PROC / "train_smote.csv")
    test = pd.read_csv(PROC / "test_scaled.csv")
    X_train, y_train = train.drop(columns=[target]), train[target]
    X_test, y_test = test.drop(columns=[target]), test[target]

    mp = params["models"]
    models = {
        "logistic_regression": LogisticRegression(**mp["logistic_regression"]),
        "random_forest": RandomForestClassifier(**mp["random_forest"]),
        "gradient_boosting": GradientBoostingClassifier(**mp["gradient_boosting"]),
    }

    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
        })
        joblib.dump(model, MODELS / f"{name}.joblib")

    table = pd.DataFrame(rows).round(4)
    table.to_csv(REPORTS / "model_comparison.csv", index=False)
    (REPORTS / "model_comparison.md").write_text(table.to_markdown(index=False) + "\n")

    # Best model: highest F1 (balances precision & recall), tie-break on accuracy
    # max() keeps the first model in list order when scores tie, so the choice is deterministic
    best = max(rows, key=lambda r: (r["f1"], r["accuracy"]))
    metrics = {"best_model": best["model"], "selection_rule": "highest F1, tie-break accuracy",
               "results": table.set_index("model").to_dict(orient="index")}
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(table.to_string(index=False))
    print("\nBest model:", best["model"])


if __name__ == "__main__":
    main()
