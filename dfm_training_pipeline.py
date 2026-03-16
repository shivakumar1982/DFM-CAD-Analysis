"""
DFM ML Training Pipeline
=========================
Trains models to predict manufacturing-relevant properties from
geometric features extracted from 3D CAD STEP files.

Tasks:
  1. Manufacturability Score (regression) — composite DFM score
  2. DFM Issue Detection (multi-label classification) — predict individual DFM flags
  3. Manufacturing Complexity (multi-class) — low / medium / high complexity

Usage:
    python dfm_training_pipeline.py --input dfm_features.csv --output_dir models/
    python dfm_training_pipeline.py --input dfm_features.csv --task all
    python dfm_training_pipeline.py --input dfm_features.csv --task complexity --tune
"""

import argparse
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    multilabel_confusion_matrix,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 1. Data loading & preprocessing
# ---------------------------------------------------------------------------

# Geometric input features (extracted from CAD)
INPUT_FEATURES = [
    "bbox_dx", "bbox_dy", "bbox_dz", "bbox_diagonal",
    "volume", "surface_area",
    "compactness", "aspect_ratio", "flatness", "elongation", "volume_to_bbox",
    "num_solids", "num_shells", "num_faces", "num_edges",
    "face_plane", "face_cylinder", "face_cone", "face_sphere", "face_torus",
    "face_bspline", "face_bezier", "face_revolution", "face_extrusion",
    "face_offset", "face_other",
    "min_cylinder_radius", "max_cylinder_radius", "mean_cylinder_radius", "std_cylinder_radius",
    "min_cone_angle", "max_cone_angle", "mean_cone_angle",
    "edge_line", "edge_circle", "edge_ellipse", "edge_bspline", "edge_bezier",
    "edge_other", "edge_degenerate",
    "min_circle_radius", "max_circle_radius", "mean_circle_radius",
]

# DFM label columns (produced by heuristic rules — used as targets)
DFM_LABELS = [
    "dfm_high_aspect_ratio",
    "dfm_has_holes",
    "dfm_small_holes",
    "dfm_potential_deep_holes",
    "dfm_has_undercut_risk",
    "dfm_has_draft_angles",
    "dfm_has_freeform_surfaces",
    "dfm_multi_body",
]


def load_and_preprocess(csv_path: str) -> pd.DataFrame:
    """Load feature CSV and clean it for training."""
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} samples with {len(df.columns)} columns")

    # Drop rows with infinite or all-NaN geometric features
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Fill NaN in numeric columns (radius/angle stats are NaN when no such feature exists)
    for col in INPUT_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(0.0)

    # Drop rows where critical features are missing
    critical = ["volume", "surface_area", "num_faces", "num_edges"]
    df.dropna(subset=[c for c in critical if c in df.columns], inplace=True)

    print(f"After cleaning: {len(df)} samples")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features that improve model performance."""
    # Ratios
    df["faces_per_edge"] = df["num_faces"] / df["num_edges"].clip(lower=1)
    df["curved_face_ratio"] = (
        df["face_cylinder"] + df["face_cone"] + df["face_sphere"] + df["face_torus"]
    ) / df["num_faces"].clip(lower=1)
    df["planar_face_ratio"] = df["face_plane"] / df["num_faces"].clip(lower=1)
    df["freeform_face_ratio"] = (
        df["face_bspline"] + df["face_bezier"]
    ) / df["num_faces"].clip(lower=1)
    df["circular_edge_ratio"] = df["edge_circle"] / df["num_edges"].clip(lower=1)

    # Log transforms for skewed features
    for col in ["volume", "surface_area", "bbox_diagonal"]:
        df[f"log_{col}"] = np.log1p(df[col].clip(lower=0))

    # Surface-to-volume ratio
    df["surface_to_volume"] = df["surface_area"] / df["volume"].clip(lower=1e-6)

    return df


ENGINEERED_FEATURES = [
    "faces_per_edge", "curved_face_ratio", "planar_face_ratio",
    "freeform_face_ratio", "circular_edge_ratio",
    "log_volume", "log_surface_area", "log_bbox_diagonal",
    "surface_to_volume",
]


def compute_manufacturability_score(df: pd.DataFrame) -> pd.Series:
    """
    Composite manufacturability score (0-100).
    Higher = easier to manufacture.
    Based on weighted DFM flags.
    """
    penalties = {
        "dfm_high_aspect_ratio": 15,
        "dfm_small_holes": 12,
        "dfm_potential_deep_holes": 10,
        "dfm_has_undercut_risk": 15,
        "dfm_has_freeform_surfaces": 10,
        "dfm_multi_body": 8,
    }
    score = 100.0
    for flag, penalty in penalties.items():
        if flag in df.columns:
            score = score - df[flag] * penalty

    # Penalize high complexity (normalize complexity score to 0-30 range)
    if "dfm_complexity_score" in df.columns:
        max_complexity = df["dfm_complexity_score"].quantile(0.95)
        complexity_penalty = (df["dfm_complexity_score"] / max(max_complexity, 1)) * 30
        score = score - complexity_penalty.clip(upper=30)

    return score.clip(lower=0, upper=100).round(2)


def compute_complexity_class(df: pd.DataFrame) -> pd.Series:
    """Assign complexity class: 0=low, 1=medium, 2=high."""
    score = df["dfm_complexity_score"]
    q33, q66 = score.quantile(0.33), score.quantile(0.66)
    return pd.cut(score, bins=[-1, q33, q66, float("inf")], labels=[0, 1, 2]).astype(int)


# ---------------------------------------------------------------------------
# 2. Model definitions
# ---------------------------------------------------------------------------

def get_regressor_candidates(tune: bool = False):
    """Return dict of regression models to evaluate."""
    models = {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=42
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42
        ),
        "xgboost": XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            reg_alpha=0.1, reg_lambda=1.0, random_state=42, verbosity=0
        ),
    }
    return models


def get_classifier_candidates(tune: bool = False):
    """Return dict of classification models to evaluate."""
    models = {
        "logistic": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=42
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42
        ),
        "xgboost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            reg_alpha=0.1, reg_lambda=1.0, random_state=42,
            verbosity=0, eval_metric="logloss",
        ),
    }
    return models


# ---------------------------------------------------------------------------
# 3. Training tasks
# ---------------------------------------------------------------------------

def train_manufacturability_score(df, feature_cols, output_dir, tune=False):
    """Task 1: Predict manufacturability score (regression)."""
    print("\n" + "=" * 60)
    print("TASK 1: Manufacturability Score Prediction (Regression)")
    print("=" * 60)

    y = compute_manufacturability_score(df)
    X = df[feature_cols].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = get_regressor_candidates(tune)
    best_model_name = None
    best_r2 = -np.inf
    results = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        results[name] = {"r2": round(r2, 4), "mae": round(mae, 4), "rmse": round(rmse, 4)}
        print(f"  {name:25s}  R²={r2:.4f}  MAE={mae:.4f}  RMSE={rmse:.4f}")

        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name

    # Hyperparameter tuning for best model
    best_model = models[best_model_name]
    if tune and best_model_name == "xgboost":
        print(f"\n  Tuning {best_model_name}...")
        param_grid = {
            "n_estimators": [200, 400],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1],
        }
        gs = GridSearchCV(best_model, param_grid, cv=3, scoring="r2", n_jobs=-1)
        gs.fit(X_train_scaled, y_train)
        best_model = gs.best_estimator_
        y_pred = best_model.predict(X_test_scaled)
        best_r2 = r2_score(y_test, y_pred)
        print(f"  Tuned R²={best_r2:.4f}  Params={gs.best_params_}")
    else:
        best_model.fit(X_train_scaled, y_train)

    # Feature importance
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        top_idx = np.argsort(importances)[-10:][::-1]
        print(f"\n  Top 10 features ({best_model_name}):")
        for i in top_idx:
            print(f"    {feature_cols[i]:35s} {importances[i]:.4f}")

    # Save
    model_path = os.path.join(output_dir, "manufacturability_regressor.joblib")
    scaler_path = os.path.join(output_dir, "manufacturability_scaler.joblib")
    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"\n  Best model: {best_model_name} (R²={best_r2:.4f})")
    print(f"  Saved to: {model_path}")

    return results


def train_dfm_issue_detector(df, feature_cols, output_dir, tune=False):
    """Task 2: Multi-label DFM issue detection (binary per flag)."""
    print("\n" + "=" * 60)
    print("TASK 2: DFM Issue Detection (Multi-Label Classification)")
    print("=" * 60)

    available_labels = [l for l in DFM_LABELS if l in df.columns]
    Y = df[available_labels].values
    X = df[feature_cols].values

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train one model per label for fine-grained control
    all_results = {}
    best_models = {}

    for i, label in enumerate(available_labels):
        y_train = Y_train[:, i]
        y_test = Y_test[:, i]

        # Skip labels with no positive samples
        if y_train.sum() == 0:
            print(f"  {label}: skipped (no positive samples in train)")
            continue

        models = get_classifier_candidates(tune)
        best_f1 = -1
        best_name = None

        for name, model in models.items():
            try:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                f1 = f1_score(y_test, y_pred, zero_division=0)
                acc = accuracy_score(y_test, y_pred)

                if f1 > best_f1:
                    best_f1 = f1
                    best_name = name
                    best_models[label] = model
            except Exception:
                continue

        if best_name:
            # Re-evaluate best
            y_pred = best_models[label].predict(X_test_scaled)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            acc = accuracy_score(y_test, y_pred)
            pos_rate = y_test.mean()
            all_results[label] = {
                "model": best_name, "f1": round(f1, 4),
                "accuracy": round(acc, 4), "pos_rate": round(pos_rate, 4),
            }
            print(f"  {label:35s}  best={best_name:18s}  F1={f1:.4f}  Acc={acc:.4f}  Pos%={pos_rate:.2%}")

    # Save all label models
    model_path = os.path.join(output_dir, "dfm_issue_models.joblib")
    scaler_path = os.path.join(output_dir, "dfm_issue_scaler.joblib")
    joblib.dump({"models": best_models, "labels": available_labels}, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"\n  Saved {len(best_models)} label models to: {model_path}")

    return all_results


def train_complexity_classifier(df, feature_cols, output_dir, tune=False):
    """Task 3: Manufacturing complexity classification (low/med/high)."""
    print("\n" + "=" * 60)
    print("TASK 3: Manufacturing Complexity Classification")
    print("=" * 60)

    y = compute_complexity_class(df)
    X = df[feature_cols].values
    class_names = ["low", "medium", "high"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = get_classifier_candidates(tune)
    best_model_name = None
    best_f1 = -1
    results = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        results[name] = {"accuracy": round(acc, 4), "f1_weighted": round(f1, 4)}
        print(f"  {name:25s}  Acc={acc:.4f}  F1(weighted)={f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name

    best_model = models[best_model_name]

    if tune and best_model_name == "xgboost":
        print(f"\n  Tuning {best_model_name}...")
        param_grid = {
            "n_estimators": [200, 400],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1],
        }
        gs = GridSearchCV(best_model, param_grid, cv=3, scoring="f1_weighted", n_jobs=-1)
        gs.fit(X_train_scaled, y_train)
        best_model = gs.best_estimator_
        y_pred = best_model.predict(X_test_scaled)
        best_f1 = f1_score(y_test, y_pred, average="weighted")
        print(f"  Tuned F1={best_f1:.4f}  Params={gs.best_params_}")
    else:
        best_model.fit(X_train_scaled, y_train)

    # Classification report
    y_pred = best_model.predict(X_test_scaled)
    print(f"\n  Classification Report ({best_model_name}):")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=4))

    # Feature importance
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        top_idx = np.argsort(importances)[-10:][::-1]
        print(f"  Top 10 features ({best_model_name}):")
        for i in top_idx:
            print(f"    {feature_cols[i]:35s} {importances[i]:.4f}")

    # Save
    model_path = os.path.join(output_dir, "complexity_classifier.joblib")
    scaler_path = os.path.join(output_dir, "complexity_scaler.joblib")
    meta_path = os.path.join(output_dir, "complexity_meta.json")
    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)
    with open(meta_path, "w") as f:
        json.dump({"class_names": class_names, "best_model": best_model_name}, f, indent=2)
    print(f"\n  Best model: {best_model_name} (F1={best_f1:.4f})")
    print(f"  Saved to: {model_path}")

    return results


# ---------------------------------------------------------------------------
# 4. Inference helper
# ---------------------------------------------------------------------------

def create_inference_script(output_dir, feature_cols):
    """Generate a standalone inference script."""
    script = f'''"""
DFM Inference — Predict manufacturability for new STEP files.

Usage:
    python dfm_inference.py --step_file part.step
    python dfm_inference.py --feature_csv new_features.csv
"""

import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd


FEATURE_COLS = {feature_cols}

MODEL_DIR = "{output_dir.replace(os.sep, '/')}"


def predict_from_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run all DFM predictions on a feature dataframe."""
    results = df[["file"]].copy() if "file" in df.columns else pd.DataFrame()

    X = df[FEATURE_COLS].fillna(0).values

    # Task 1: Manufacturability score
    scaler = joblib.load(os.path.join(MODEL_DIR, "manufacturability_scaler.joblib"))
    model = joblib.load(os.path.join(MODEL_DIR, "manufacturability_regressor.joblib"))
    X_scaled = scaler.transform(X)
    results["manufacturability_score"] = np.clip(model.predict(X_scaled), 0, 100).round(2)

    # Task 2: DFM issue detection
    issue_scaler = joblib.load(os.path.join(MODEL_DIR, "dfm_issue_scaler.joblib"))
    issue_data = joblib.load(os.path.join(MODEL_DIR, "dfm_issue_models.joblib"))
    X_issue = issue_scaler.transform(X)
    for label, lbl_model in issue_data["models"].items():
        results[label] = lbl_model.predict(X_issue)

    # Task 3: Complexity class
    cx_scaler = joblib.load(os.path.join(MODEL_DIR, "complexity_scaler.joblib"))
    cx_model = joblib.load(os.path.join(MODEL_DIR, "complexity_classifier.joblib"))
    with open(os.path.join(MODEL_DIR, "complexity_meta.json")) as f:
        meta = json.load(f)
    X_cx = cx_scaler.transform(X)
    pred_class = cx_model.predict(X_cx)
    results["complexity_class"] = [meta["class_names"][int(c)] for c in pred_class]

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_csv", help="CSV with pre-extracted features")
    parser.add_argument("--step_file", help="Single STEP file (requires dfm_feature_extractor.py)")
    args = parser.parse_args()

    if args.feature_csv:
        df = pd.read_csv(args.feature_csv)
        df = df.fillna(0)
    elif args.step_file:
        from dfm_feature_extractor import extract_features, engineer_features_single
        features = extract_features(args.step_file)
        df = pd.DataFrame([features])
    else:
        print("Provide --feature_csv or --step_file")
        sys.exit(1)

    results = predict_from_features(df)
    print("\\n--- DFM Predictions ---")
    print(results.to_string(index=False))
'''

    path = os.path.join(output_dir, "dfm_inference.py")
    with open(path, "w") as f:
        f.write(script)
    print(f"\nInference script saved to: {path}")


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="DFM ML Training Pipeline")
    parser.add_argument("--input", required=True, help="Feature CSV from dfm_feature_extractor.py")
    parser.add_argument("--output_dir", default="models", help="Directory to save trained models")
    parser.add_argument("--task", default="all", choices=["all", "score", "issues", "complexity"])
    parser.add_argument("--tune", action="store_true", help="Enable hyperparameter tuning")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load and preprocess
    df = load_and_preprocess(args.input)
    df = engineer_features(df)

    feature_cols = [c for c in INPUT_FEATURES + ENGINEERED_FEATURES if c in df.columns]
    print(f"Using {len(feature_cols)} features")

    # Save feature column list
    with open(os.path.join(args.output_dir, "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)

    all_results = {}

    if args.task in ("all", "score"):
        all_results["manufacturability_score"] = train_manufacturability_score(
            df, feature_cols, args.output_dir, args.tune
        )

    if args.task in ("all", "issues"):
        all_results["dfm_issues"] = train_dfm_issue_detector(
            df, feature_cols, args.output_dir, args.tune
        )

    if args.task in ("all", "complexity"):
        all_results["complexity"] = train_complexity_classifier(
            df, feature_cols, args.output_dir, args.tune
        )

    # Save results summary
    results_path = os.path.join(args.output_dir, "training_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll results saved to: {results_path}")

    # Generate inference script
    create_inference_script(args.output_dir, feature_cols)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Models saved to:     {args.output_dir}/")
    print(f"  Inference script:    {args.output_dir}/dfm_inference.py")
    print(f"  Training results:    {results_path}")


if __name__ == "__main__":
    main()
