"""Step 1: split -> MinMax scale -> SMOTE (train only). Saves every dataset version."""
from pathlib import Path

import joblib
import pandas as pd
import yaml
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

OUT = Path("data/processed")
MODELS = Path("models")


def main() -> None:
    params = yaml.safe_load(open("params.yaml"))
    target = params["data"]["target"]
    df = pd.read_csv(params["data"]["raw_path"])
    X, y = df.drop(columns=[target]), df[target]

    # 1. 80/20 stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=params["split"]["test_size"],
        random_state=params["split"]["random_state"],
        stratify=y,
    )

    # 2. Min-Max scaling: fit on TRAIN only, then apply to test (no leakage)
    scaler = MinMaxScaler()
    X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_test_sc = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)

    # 3. SMOTE on the training set ONLY; test set stays untouched
    smote = SMOTE(random_state=params["smote"]["random_state"])
    X_res, y_res = smote.fit_resample(X_train_sc, y_train)
    X_res = pd.DataFrame(X_res, columns=X.columns)

    # 4. Save every dataset version (tracked by DVC)
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    pd.concat([X_train, y_train], axis=1).to_csv(OUT / "train_split.csv", index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(OUT / "test_split.csv", index=False)
    pd.concat([X_train_sc, y_train], axis=1).to_csv(OUT / "train_scaled.csv", index=False)
    pd.concat([X_test_sc, y_test], axis=1).to_csv(OUT / "test_scaled.csv", index=False)
    pd.concat([X_res, y_res.reset_index(drop=True)], axis=1).to_csv(OUT / "train_smote.csv", index=False)
    joblib.dump(scaler, MODELS / "scaler.joblib")

    print("train/test:", X_train.shape, X_test.shape)
    print("train class counts before SMOTE:", y_train.value_counts().sort_index().to_dict())
    print("train class counts after  SMOTE:", y_res.value_counts().sort_index().to_dict())
    print("test  class counts (untouched): ", y_test.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
