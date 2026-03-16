"""
Retrain DFM Models with Expert Labels
=======================================
After experts annotate models via the labeling tool, this script
retrains models using real expert judgments instead of heuristic rules.

New tasks trained:
  1. Expert Manufacturability Rating (regression, 1-5 scale)
  2. Expert DFM Issue Detection (multi-label, 15 issue types)
  3. Manufacturing Difficulty (ordinal classification)
  4. Cost Tier Prediction (ordinal classification)
  5. Process Recommendation (multi-class classification)

Usage:
    python dfm_retrain_with_expert_labels.py --min_labels 30
"""

import argparse
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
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
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

# Feature columns (same as original pipeline + engineered)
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

EXPERT_ISSUES = [
    "expert_thin_walls", "expert_deep_pockets", "expert_sharp_internal_corners",
    "expert_undercuts", "expert_insufficient_draft", "expert_tight_tolerances",
    "expert_small_features", "expert_thin_ribs", "expert_non_uniform_walls",
    "expert_deep_holes", "expert_inaccessible_features", "expert_freeform_surfaces",
    "expert_large_flat_surfaces", "expert_thread_requirements", "expert_surface_finish",
]

DIFFICULTY_ORDER = ["Very Easy", "Easy", "Moderate", "Difficult", "Very Difficult"]
COST_ORDER = ["Very Low", "Low", "Medium", "High", "Very High"]


def engineer_features(df):
    """Same feature engineering as the original pipeline."""
    df["faces_per_edge"] = df["num_faces"] / df["num_edges"].clip(lower=1)
    df["curved_face_ratio"] = (
        df["face_cylinder"] + df["face_cone"] + df["face_sphere"] + df["face_torus"]
    ) / df["num_faces"].clip(lower=1)
    df["planar_face_ratio"] = df["face_plane"] / df["num_faces"].clip(lower=1)
    df["freeform_face_ratio"] = (
        df["face_bspline"] + df["face_bezier"]
    ) / df["num_faces"].clip(lower=1)
    df["circular_edge_ratio"] = df["edge_circle"] / df["num_edges"].clip(lower=1)
    for col in ["volume", "surface_area", "bbox_diagonal"]:
        df[f"log_{col}"] = np.log1p(df[col].clip(lower=0))
    df["surface_to_volume"] = df["surface_area"] / df["volume"].clip(lower=1e-6)
    return df


ENGINEERED_FEATURES = [
    "faces_per_edge", "curved_face_ratio", "planar_face_ratio",
    "freeform_face_ratio", "circular_edge_ratio",
    "log_volume", "log_surface_area", "log_bbox_diagonal",
    "surface_to_volume",
]


def evaluate_models(X_train, X_test, y_train, y_test, task_type="regression"):
    """Train and evaluate multiple models, return the best one."""
    if task_type == "regression":
        candidates = {
            "ridge": Ridge(alpha=1.0),
            "random_forest": RandomForestRegressor(n_estimators=200, max_depth=10, n_jobs=-1, random_state=42),
            "gradient_boosting": GradientBoostingRegressor(n_estimators=200, max_depth=5, random_state=42),
            "xgboost": XGBRegressor(n_estimators=200, max_depth=6, random_state=42, verbosity=0),
        }
        metric_fn = r2_score
        metric_name = "R²"
        higher_better = True
    else:
        candidates = {
            "logistic": LogisticRegression(max_iter=1000, random_state=42),
            "random_forest": RandomForestClassifier(n_estimators=200, max_depth=10, n_jobs=-1, random_state=42),
            "gradient_boosting": GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42),
            "xgboost": XGBClassifier(n_estimators=200, max_depth=6, random_state=42, verbosity=0, eval_metric="logloss"),
        }
        metric_fn = lambda y, p: f1_score(y, p, average="weighted", zero_division=0)
        metric_name = "F1"
        higher_better = True

    best_score = -np.inf
    best_name = None
    best_model = None

    for name, model in candidates.items():
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            score = metric_fn(y_test, y_pred)
            print(f"    {name:25s}  {metric_name}={score:.4f}")
            if score > best_score:
                best_score = score
                best_name = name
                best_model = model
        except Exception as e:
            print(f"    {name:25s}  FAILED: {e}")

    return best_model, best_name, best_score


def main():
    parser = argparse.ArgumentParser(description="Retrain DFM models with expert labels")
    parser.add_argument("--input", default="dfm_features_labeled.csv", help="Merged features + labels CSV")
    parser.add_argument("--output_dir", default="models_expert", help="Output directory for expert models")
    parser.add_argument("--min_labels", type=int, default=20, help="Min labeled samples required to train")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load merged data
    if not os.path.exists(args.input):
        print(f"ERROR: {args.input} not found.")
        print("Run the labeling tool first, then click 'Merge with Features CSV'.")
        return

    df = pd.read_csv(args.input)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    for col in INPUT_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    df = engineer_features(df)
    print(f"Loaded {len(df)} expert-labeled samples")

    if len(df) < args.min_labels:
        print(f"Need at least {args.min_labels} labels. Currently have {len(df)}.")
        print("Continue labeling models in the labeling tool.")
        return

    feature_cols = [c for c in INPUT_FEATURES + ENGINEERED_FEATURES if c in df.columns]
    X = df[feature_cols].values

    scaler = RobustScaler()
    results = {}

    # ---- Task 1: Expert Manufacturability Rating (1-5) ----
    if "manufacturability_rating" in df.columns:
        print("\n" + "=" * 60)
        print("TASK 1: Expert Manufacturability Rating (Regression)")
        print("=" * 60)

        y = df["manufacturability_rating"].values
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        model, name, score = evaluate_models(X_train_s, X_test_s, y_train, y_test, "regression")
        y_pred = model.predict(X_test_s)
        mae = mean_absolute_error(y_test, y_pred)
        print(f"\n  Best: {name} (R²={score:.4f}, MAE={mae:.4f})")

        joblib.dump(model, os.path.join(args.output_dir, "expert_rating_model.joblib"))
        joblib.dump(scaler.fit(X), os.path.join(args.output_dir, "expert_scaler.joblib"))
        results["rating"] = {"model": name, "r2": round(score, 4), "mae": round(mae, 4)}

    # ---- Task 2: Expert DFM Issue Detection (Multi-label) ----
    available_issues = [c for c in EXPERT_ISSUES if c in df.columns]
    if available_issues:
        print("\n" + "=" * 60)
        print("TASK 2: Expert DFM Issue Detection (Multi-Label)")
        print("=" * 60)

        issue_models = {}
        issue_results = {}
        X_train, X_test, _, _ = train_test_split(X, df[available_issues].values, test_size=0.2, random_state=42)

        scaler_issues = RobustScaler()
        X_train_s = scaler_issues.fit_transform(X_train)
        X_test_s = scaler_issues.transform(X_test)

        for issue_col in available_issues:
            y = df[issue_col].values
            _, _, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            pos_rate = y_train.mean()
            if pos_rate == 0 or pos_rate == 1:
                print(f"  {issue_col:40s}  SKIPPED (all same class, pos_rate={pos_rate:.0%})")
                continue

            print(f"  {issue_col}  (pos_rate={pos_rate:.1%})")
            model, name, score = evaluate_models(X_train_s, X_test_s, y_train, y_test, "classification")
            issue_models[issue_col] = model
            issue_results[issue_col] = {"model": name, "f1": round(score, 4)}

        joblib.dump({"models": issue_models, "labels": available_issues},
                     os.path.join(args.output_dir, "expert_issue_models.joblib"))
        joblib.dump(scaler_issues, os.path.join(args.output_dir, "expert_issue_scaler.joblib"))
        results["issues"] = issue_results

    # ---- Task 3: Manufacturing Difficulty (Ordinal) ----
    if "difficulty" in df.columns:
        print("\n" + "=" * 60)
        print("TASK 3: Manufacturing Difficulty (Classification)")
        print("=" * 60)

        le = LabelEncoder()
        le.classes_ = np.array(DIFFICULTY_ORDER)
        y = le.transform(df["difficulty"].values)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler_diff = RobustScaler()
        X_train_s = scaler_diff.fit_transform(X_train)
        X_test_s = scaler_diff.transform(X_test)

        model, name, score = evaluate_models(X_train_s, X_test_s, y_train, y_test, "classification")
        y_pred = model.predict(X_test_s)
        print(f"\n  Best: {name} (F1={score:.4f})")
        print(classification_report(y_test, y_pred, target_names=DIFFICULTY_ORDER, digits=4, zero_division=0))

        joblib.dump(model, os.path.join(args.output_dir, "expert_difficulty_model.joblib"))
        joblib.dump(scaler_diff, os.path.join(args.output_dir, "expert_difficulty_scaler.joblib"))
        joblib.dump(le, os.path.join(args.output_dir, "expert_difficulty_encoder.joblib"))
        results["difficulty"] = {"model": name, "f1": round(score, 4)}

    # ---- Task 4: Cost Tier (Ordinal) ----
    if "cost_tier" in df.columns:
        print("\n" + "=" * 60)
        print("TASK 4: Cost Tier Prediction (Classification)")
        print("=" * 60)

        le_cost = LabelEncoder()
        le_cost.classes_ = np.array(COST_ORDER)
        y = le_cost.transform(df["cost_tier"].values)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler_cost = RobustScaler()
        X_train_s = scaler_cost.fit_transform(X_train)
        X_test_s = scaler_cost.transform(X_test)

        model, name, score = evaluate_models(X_train_s, X_test_s, y_train, y_test, "classification")
        print(f"\n  Best: {name} (F1={score:.4f})")

        joblib.dump(model, os.path.join(args.output_dir, "expert_cost_model.joblib"))
        joblib.dump(scaler_cost, os.path.join(args.output_dir, "expert_cost_scaler.joblib"))
        joblib.dump(le_cost, os.path.join(args.output_dir, "expert_cost_encoder.joblib"))
        results["cost_tier"] = {"model": name, "f1": round(score, 4)}

    # ---- Task 5: Process Recommendation ----
    if "primary_process" in df.columns:
        valid = df[df["primary_process"].notna() & (df["primary_process"] != "")]
        if len(valid) >= 10:
            print("\n" + "=" * 60)
            print("TASK 5: Process Recommendation (Multi-Class)")
            print("=" * 60)

            le_proc = LabelEncoder()
            y = le_proc.fit_transform(valid["primary_process"].values)
            X_proc = valid[feature_cols].values

            X_train, X_test, y_train, y_test = train_test_split(X_proc, y, test_size=0.2, random_state=42)
            scaler_proc = RobustScaler()
            X_train_s = scaler_proc.fit_transform(X_train)
            X_test_s = scaler_proc.transform(X_test)

            model, name, score = evaluate_models(X_train_s, X_test_s, y_train, y_test, "classification")
            print(f"\n  Best: {name} (F1={score:.4f})")
            print(f"  Classes: {list(le_proc.classes_)}")

            joblib.dump(model, os.path.join(args.output_dir, "expert_process_model.joblib"))
            joblib.dump(scaler_proc, os.path.join(args.output_dir, "expert_process_scaler.joblib"))
            joblib.dump(le_proc, os.path.join(args.output_dir, "expert_process_encoder.joblib"))
            results["process"] = {"model": name, "f1": round(score, 4)}

    # Save all results
    with open(os.path.join(args.output_dir, "expert_training_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Save feature columns
    with open(os.path.join(args.output_dir, "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)

    print("\n" + "=" * 60)
    print("EXPERT MODEL TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Models saved to: {args.output_dir}/")
    print(f"  Results: {args.output_dir}/expert_training_results.json")


if __name__ == "__main__":
    main()
