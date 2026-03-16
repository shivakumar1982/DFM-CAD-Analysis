"""
DFM CAD Analysis — Streamlit Cloud Demo
=========================================
Lightweight version of the DFM labeling & prediction tool.
Works with pre-extracted features (no OpenCASCADE dependency needed).

Supports:
  - Upload a feature CSV or use the bundled sample
  - View DFM predictions (manufacturability, issues, complexity)
  - Expert labeling interface
  - Dataset statistics & visualizations
"""

import json
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

APP_DIR = Path(__file__).parent
SAMPLE_CSV = APP_DIR / "sample_features.csv"
LABELS_FILE = APP_DIR / "expert_labels.json"

MANUFACTURING_PROCESSES = [
    "CNC Milling", "CNC Turning", "Injection Molding", "Sheet Metal",
    "3D Printing (FDM)", "3D Printing (SLA/SLS)", "Die Casting",
    "Investment Casting", "Forging", "Stamping",
]

DFM_ISSUES = {
    "thin_walls": "Thin walls (< 1mm for metals, < 0.5mm for plastics)",
    "deep_pockets": "Deep pockets or slots (depth > 4x width)",
    "sharp_internal_corners": "Sharp internal corners (no fillet/radius)",
    "undercuts": "Undercuts or internal cavities",
    "insufficient_draft": "Insufficient draft angles for molding/casting",
    "tight_tolerances": "Tight tolerances required (< 0.05mm)",
    "small_features": "Small features difficult to machine/mold",
    "thin_ribs": "Thin ribs or projections",
    "non_uniform_walls": "Non-uniform wall thickness",
    "deep_holes": "Deep holes (depth > 10x diameter)",
    "inaccessible_features": "Features inaccessible to tooling",
    "freeform_surfaces": "Complex freeform surfaces",
    "large_flat_surfaces": "Large flat surfaces (warping risk)",
    "thread_requirements": "Thread or tap requirements",
    "surface_finish": "Special surface finish needed",
}

DIFFICULTY_LEVELS = ["Very Easy", "Easy", "Moderate", "Difficult", "Very Difficult"]
COST_TIERS = ["Very Low", "Low", "Medium", "High", "Very High"]


# ---------------------------------------------------------------------------
# DFM Prediction (rule-based, no model files needed)
# ---------------------------------------------------------------------------

def compute_manufacturability_score(row):
    """Composite manufacturability score (0-100). Higher = easier."""
    score = 100.0
    penalties = {
        "dfm_high_aspect_ratio": 15,
        "dfm_small_holes": 12,
        "dfm_potential_deep_holes": 10,
        "dfm_has_undercut_risk": 15,
        "dfm_has_freeform_surfaces": 10,
        "dfm_multi_body": 8,
    }
    for flag, penalty in penalties.items():
        if flag in row and row[flag] == 1:
            score -= penalty

    complexity = row.get("dfm_complexity_score", 0)
    score -= min((complexity / 500) * 30, 30)
    return max(0, min(100, round(score, 1)))


def compute_complexity_label(row):
    """Simple complexity classification."""
    score = row.get("dfm_complexity_score", 0)
    if score < 100:
        return "Low"
    elif score < 400:
        return "Medium"
    else:
        return "High"


def get_detected_issues(row):
    """List auto-detected DFM issues."""
    issues = []
    if row.get("dfm_high_aspect_ratio", 0) == 1:
        issues.append("High aspect ratio (thin/elongated part)")
    if row.get("dfm_has_holes", 0) == 1:
        issues.append(f"Contains holes ({int(row.get('dfm_num_holes', 0))} cylindrical faces)")
    if row.get("dfm_small_holes", 0) == 1:
        issues.append(f"Small holes detected (min radius: {row.get('min_cylinder_radius', 'N/A')}mm)")
    if row.get("dfm_potential_deep_holes", 0) == 1:
        issues.append("Potential deep holes")
    if row.get("dfm_has_undercut_risk", 0) == 1:
        issues.append("Undercut risk (toroidal/conical features)")
    if row.get("dfm_has_draft_angles", 0) == 1:
        issues.append("Draft angles present (conical faces)")
    if row.get("dfm_has_freeform_surfaces", 0) == 1:
        issues.append(f"Freeform surfaces ({row.get('dfm_freeform_ratio', 0):.0%} of faces)")
    if row.get("dfm_multi_body", 0) == 1:
        issues.append("Multi-body part (assembly required)")
    return issues


# ---------------------------------------------------------------------------
# Label persistence
# ---------------------------------------------------------------------------

def load_labels():
    if LABELS_FILE.exists():
        with open(LABELS_FILE, "r") as f:
            return json.load(f)
    return {}


def save_labels(labels):
    with open(LABELS_FILE, "w") as f:
        json.dump(labels, f, indent=2)


# ---------------------------------------------------------------------------
# App pages
# ---------------------------------------------------------------------------

def page_dashboard(df):
    """Overview dashboard with dataset statistics."""
    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Models", len(df))
    col2.metric("Avg Faces", f"{df['num_faces'].mean():.0f}")
    col3.metric("With Holes", f"{df['dfm_has_holes'].sum()}")
    col4.metric("Freeform", f"{df['dfm_has_freeform_surfaces'].sum()}")

    # Add predictions
    df["mfg_score"] = df.apply(compute_manufacturability_score, axis=1)
    df["complexity"] = df.apply(compute_complexity_label, axis=1)

    st.subheader("Manufacturability Score Distribution")
    hist_data = pd.cut(df["mfg_score"], bins=[0, 30, 50, 70, 85, 100],
                       labels=["Very Hard", "Hard", "Moderate", "Easy", "Very Easy"])
    st.bar_chart(hist_data.value_counts().sort_index())

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Complexity Distribution")
        st.bar_chart(df["complexity"].value_counts())

    with col_right:
        st.subheader("DFM Flags Summary")
        flag_cols = [c for c in df.columns if c.startswith("dfm_") and c != "dfm_complexity_score"
                     and c != "dfm_freeform_ratio" and c != "dfm_num_holes"]
        flag_sums = {c.replace("dfm_", ""): int(df[c].sum()) for c in flag_cols}
        st.bar_chart(pd.Series(flag_sums))

    st.subheader("Feature Correlations")
    key_features = ["volume", "surface_area", "num_faces", "num_edges",
                    "aspect_ratio", "compactness", "face_cylinder", "face_bspline"]
    available = [c for c in key_features if c in df.columns]
    st.dataframe(df[available].corr().round(3), use_container_width=True)

    st.subheader("Sample Data")
    display_cols = ["file", "volume", "surface_area", "num_faces", "num_edges",
                    "aspect_ratio", "mfg_score", "complexity"]
    display_cols = [c for c in display_cols if c in df.columns]
    st.dataframe(df[display_cols].head(20), use_container_width=True)


def page_analysis(df):
    """Analyze individual models."""
    st.header("Model Analysis")

    model_file = st.selectbox("Select a model", df["file"].tolist())
    row = df[df["file"] == model_file].iloc[0]

    # Predictions
    mfg_score = compute_manufacturability_score(row)
    complexity = compute_complexity_label(row)
    issues = get_detected_issues(row)

    col1, col2, col3 = st.columns(3)
    col1.metric("Manufacturability Score", f"{mfg_score}/100",
                delta="Easy" if mfg_score >= 70 else ("Moderate" if mfg_score >= 50 else "Hard"))
    col2.metric("Complexity", complexity)
    col3.metric("Total Issues", len(issues))

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Geometry")
        geo_data = {
            "Volume": f"{row.get('volume', 0):.2f}",
            "Surface Area": f"{row.get('surface_area', 0):.2f}",
            "Bounding Box": f"{row.get('bbox_dx', 0):.1f} x {row.get('bbox_dy', 0):.1f} x {row.get('bbox_dz', 0):.1f}",
            "Aspect Ratio": f"{row.get('aspect_ratio', 0):.2f}",
            "Compactness": f"{row.get('compactness', 0):.4f}",
        }
        for k, v in geo_data.items():
            st.markdown(f"**{k}:** {v}")

        st.subheader("Topology")
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Faces", int(row.get("num_faces", 0)))
        t2.metric("Edges", int(row.get("num_edges", 0)))
        t3.metric("Solids", int(row.get("num_solids", 0)))
        t4.metric("Shells", int(row.get("num_shells", 0)))

    with col_right:
        st.subheader("Face Types")
        face_types = {
            "Planar": int(row.get("face_plane", 0)),
            "Cylindrical": int(row.get("face_cylinder", 0)),
            "Conical": int(row.get("face_cone", 0)),
            "Spherical": int(row.get("face_sphere", 0)),
            "Toroidal": int(row.get("face_torus", 0)),
            "B-Spline": int(row.get("face_bspline", 0)),
            "Bezier": int(row.get("face_bezier", 0)),
        }
        st.bar_chart(pd.Series(face_types))

        st.subheader("Detected DFM Issues")
        if issues:
            for issue in issues:
                st.warning(issue)
        else:
            st.success("No DFM issues detected")


def page_labeling(df):
    """Expert labeling interface."""
    st.header("Expert Labeling")

    labels = load_labels()
    total = len(df)
    labeled = sum(1 for _, r in df.iterrows() if r["file"] in labels)
    st.progress(labeled / max(total, 1), text=f"Progress: {labeled}/{total} labeled")

    # Filter
    filter_mode = st.radio("Show:", ["Unlabeled only", "All", "Labeled only"], horizontal=True)
    if filter_mode == "Unlabeled only":
        df_show = df[~df["file"].isin(labels)]
    elif filter_mode == "Labeled only":
        df_show = df[df["file"].isin(labels)]
    else:
        df_show = df

    if len(df_show) == 0:
        st.info("No models match filter.")
        return

    idx = st.number_input("Model index", 0, len(df_show) - 1, 0)
    row = df_show.iloc[idx]
    model_file = row["file"]

    st.subheader(f"Model: {model_file}")

    # Show auto-detected info
    mfg_score = compute_manufacturability_score(row)
    issues = get_detected_issues(row)
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Auto Manufacturability Score", f"{mfg_score}/100")
        st.markdown(f"**Faces:** {int(row.get('num_faces', 0))} | **Edges:** {int(row.get('num_edges', 0))} | **Aspect Ratio:** {row.get('aspect_ratio', 0):.2f}")
    with col2:
        st.markdown("**Auto-detected issues:**")
        for issue in issues[:5]:
            st.caption(f"- {issue}")

    st.markdown("---")

    # Label form
    existing = labels.get(model_file, {})

    with st.form(key=f"form_{model_file}"):
        col_l, col_r = st.columns(2)

        with col_l:
            st.markdown("**Manufacturing Assessment**")
            rating = st.slider("Manufacturability (1=Very Hard, 5=Very Easy)", 1, 5,
                               existing.get("manufacturability_rating", 3))
            suitable = st.multiselect("Suitable Processes", MANUFACTURING_PROCESSES,
                                      default=existing.get("suitable_processes", []))
            primary = st.selectbox("Primary Process", [""] + MANUFACTURING_PROCESSES,
                                   index=(MANUFACTURING_PROCESSES.index(existing["primary_process"]) + 1
                                          if existing.get("primary_process") in MANUFACTURING_PROCESSES else 0))
            difficulty = st.select_slider("Difficulty", DIFFICULTY_LEVELS,
                                          value=existing.get("difficulty", "Moderate"))
            cost = st.select_slider("Cost Tier", COST_TIERS,
                                     value=existing.get("cost_tier", "Medium"))

        with col_r:
            st.markdown("**DFM Issues**")
            existing_issues = existing.get("dfm_issues", [])
            selected_issues = []
            for key, desc in DFM_ISSUES.items():
                if st.checkbox(desc, value=key in existing_issues, key=f"iss_{model_file}_{key}"):
                    selected_issues.append(key)

        notes = st.text_area("Notes / Design Changes", existing.get("notes", ""), height=80)
        confidence = st.slider("Confidence", 1, 5, existing.get("confidence", 3))
        annotator = st.text_input("Your Name", existing.get("annotator",
                                  st.session_state.get("annotator", "")))

        submitted = st.form_submit_button("Save Label", type="primary")

    if submitted:
        labels[model_file] = {
            "manufacturability_rating": rating,
            "suitable_processes": suitable,
            "primary_process": primary if primary else None,
            "difficulty": difficulty,
            "cost_tier": cost,
            "dfm_issues": selected_issues,
            "notes": notes,
            "confidence": confidence,
            "annotator": annotator,
            "timestamp": datetime.now().isoformat(),
        }
        save_labels(labels)
        st.session_state["annotator"] = annotator
        st.success(f"Saved label for {model_file}")

    # Export
    st.markdown("---")
    if st.button("Export all labels as CSV"):
        if labels:
            rows = []
            for f, l in labels.items():
                flat = {"file": f, **{k: v for k, v in l.items()
                        if k not in ("suitable_processes", "dfm_issues")}}
                flat["suitable_processes"] = "|".join(l.get("suitable_processes", []))
                for ik in DFM_ISSUES:
                    flat[f"expert_{ik}"] = int(ik in l.get("dfm_issues", []))
                rows.append(flat)
            csv_df = pd.DataFrame(rows)
            st.download_button("Download CSV", csv_df.to_csv(index=False),
                               "expert_labels.csv", "text/csv")


def page_upload(df):
    """Upload new feature data."""
    st.header("Upload Features")
    st.markdown("Upload a CSV generated by `dfm_feature_extractor.py` to analyze new models.")

    uploaded = st.file_uploader("Upload feature CSV", type=["csv"])
    if uploaded:
        new_df = pd.read_csv(uploaded)
        st.success(f"Loaded {len(new_df)} models")

        new_df["mfg_score"] = new_df.apply(compute_manufacturability_score, axis=1)
        new_df["complexity"] = new_df.apply(compute_complexity_label, axis=1)

        st.dataframe(new_df[["file", "num_faces", "num_edges", "aspect_ratio",
                             "mfg_score", "complexity"]].head(50), use_container_width=True)

        st.download_button("Download with predictions",
                           new_df.to_csv(index=False), "predictions.csv", "text/csv")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="DFM CAD Analysis", layout="wide")
    st.title("DFM CAD Analysis")
    st.caption("ML-powered Design for Manufacturing analysis of 3D CAD models")

    # Load data
    if SAMPLE_CSV.exists():
        df = pd.read_csv(SAMPLE_CSV)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.fillna(0, inplace=True)
    else:
        df = None

    # Navigation
    page = st.sidebar.radio("Navigate", ["Dashboard", "Model Analysis", "Expert Labeling", "Upload"])

    if page == "Dashboard":
        if df is not None:
            page_dashboard(df)
        else:
            st.warning("No sample data found. Use the Upload page.")
    elif page == "Model Analysis":
        if df is not None:
            page_analysis(df)
        else:
            st.warning("No sample data found. Use the Upload page.")
    elif page == "Expert Labeling":
        if df is not None:
            page_labeling(df)
        else:
            st.warning("No sample data found. Use the Upload page.")
    elif page == "Upload":
        page_upload(df)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**DFM-CAD-Analysis**")
    st.sidebar.markdown("[GitHub](https://github.com/shivakumar1982/DFM-CAD-Analysis)")


if __name__ == "__main__":
    main()
