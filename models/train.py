"""
train.py — train the Random Forest flood classifier.

Target: `flood` = water after the event AND not water before (threshold-derived labels).
Features: pre-event VV (dB), post-event VV (dB), difference.
Only pixels observed on both dates are used (see preprocess.py).

NOTE: the labels are produced by a threshold rule on a model input, so the model is
expected to reproduce that rule. See evaluate.py and README for what that means.
"""

from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

RANDOM_STATE = 42


def train_model():
    data_dir = Path("data/processed")
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)

    print("Loading processed arrays...")
    X = np.load(data_dir / "X_features.npy")
    y = np.load(data_dir / "y_labels.npy")
    print(f"  {len(y):,} valid pixels, {int(y.sum()):,} flooded ({y.mean()*100:.2f}%)")

    # Stratified split: 70% held-out test, 30% train (all of it used for training).
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )
    # NB: for the held-out spatial evaluation see evaluate.py.
    print(f"Training Random Forest on {len(y_train):,} pixels...")
    rf = RandomForestClassifier(
        n_estimators=50, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf.fit(X_train, y_train)

    print("\n--- Held-out (random pixel split) report ---")
    print(classification_report(y_test, rf.predict(X_test), target_names=["Not flooded", "Flooded"]))

    print("--- Feature importances ---")
    for name, imp in zip(["Pre-Flood (VV)", "Post-Flood (VV)", "Difference"], rf.feature_importances_):
        print(f"{name}: {imp * 100:.2f}%")

    path = model_dir / "sar_flood_rf_model.pkl"
    joblib.dump(rf, path)
    print(f"\nSaved trained model to: {path}")


if __name__ == "__main__":
    train_model()
