"""
DFM Expert Labeling Tool
=========================
Streamlit app for manufacturing engineers to review CAD models,
see auto-detected DFM features, and add expert annotations.

Usage:
    streamlit run dfm_labeling_tool.py
"""

import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import trimesh

from OCP.STEPControl import STEPControl_Reader
from OCP.StlAPI import StlAPI_Writer
from OCP.BRepMesh import BRepMesh_IncrementalMesh

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent
FEATURES_CSV = DATA_DIR / "dfm_features.csv"
STEP_DIR = DATA_DIR / "abc_0000_step"
LABELS_FILE = DATA_DIR / "expert_labels.json"
STL_CACHE_DIR = DATA_DIR / "stl_cache"

MANUFACTURING_PROCESSES = [
    "CNC Milling",
    "CNC Turning",
    "Injection Molding",
    "Sheet Metal",
    "3D Printing (FDM)",
    "3D Printing (SLA/SLS)",
    "Die Casting",
    "Investment Casting",
    "Forging",
    "Stamping",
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
# Helper functions
# ---------------------------------------------------------------------------

def load_labels() -> dict:
    """Load existing expert labels from JSON."""
    if LABELS_FILE.exists():
        with open(LABELS_FILE, "r") as f:
            return json.load(f)
    return {}


def save_labels(labels: dict):
    """Save expert labels to JSON."""
    with open(LABELS_FILE, "w") as f:
        json.dump(labels, f, indent=2)


def step_to_stl(step_path: str, stl_path: str, linear_deflection: float = 0.5):
    """Convert a STEP file to STL for visualization."""
    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_path))
    if status != 1:
        raise RuntimeError(f"Failed to read: {step_path}")
    reader.TransferRoots()
    shape = reader.OneShape()

    mesh = BRepMesh_IncrementalMesh(shape, linear_deflection)
    mesh.Perform()

    writer = StlAPI_Writer()
    writer.Write(shape, str(stl_path))


def get_stl_path(step_path: str) -> str:
    """Get or create cached STL for a STEP file."""
    STL_CACHE_DIR.mkdir(exist_ok=True)
    step_name = Path(step_path).stem
    stl_path = STL_CACHE_DIR / f"{step_name}.stl"

    if not stl_path.exists():
        try:
            step_to_stl(step_path, str(stl_path))
        except Exception as e:
            return None
    return str(stl_path)


def render_3d_model(stl_path: str):
    """Render a 3D model using trimesh in Streamlit."""
    try:
        mesh = trimesh.load(stl_path)
        scene = mesh.scene() if not isinstance(mesh, trimesh.Scene) else mesh

        # Export to glTF for Streamlit's 3D viewer (via HTML)
        png_data = scene.save_image(resolution=[600, 450])
        if png_data:
            st.image(png_data, caption="3D Model Preview", use_container_width=True)
        else:
            st.info("3D preview not available (no display). Model loaded successfully.")

        # Show mesh stats
        if hasattr(mesh, "vertices"):
            col1, col2, col3 = st.columns(3)
            col1.metric("Vertices", f"{len(mesh.vertices):,}")
            col2.metric("Faces (mesh)", f"{len(mesh.faces):,}")
            col3.metric("Watertight", "Yes" if mesh.is_watertight else "No")
    except Exception as e:
        st.warning(f"Could not render 3D preview: {e}")


def find_step_file(model_id: str) -> str:
    """Find the STEP file for a given model ID (folder name)."""
    model_dir = STEP_DIR / model_id
    if model_dir.exists():
        for f in model_dir.iterdir():
            if f.suffix.lower() in (".step", ".stp"):
                return str(f)
    return None


# ---------------------------------------------------------------------------
# Streamlit App
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="DFM Expert Labeling Tool",
        page_icon="⚙️",  # noqa: RUF001
        layout="wide",
    )

    st.title("DFM Expert Labeling Tool")
    st.markdown("Review CAD models and annotate manufacturing issues for ML training.")

    # Load data
    if not FEATURES_CSV.exists():
        st.error(f"Feature CSV not found: {FEATURES_CSV}")
        st.stop()

    df = pd.read_csv(FEATURES_CSV)
    labels = load_labels()

    # --------------- Sidebar: Navigation ---------------
    st.sidebar.header("Navigation")

    # Progress
    total = len(df)
    labeled = sum(1 for _, row in df.iterrows()
                  if row["file"].replace(".step", "").replace(".stp", "") in labels
                  or row["file"] in labels)
    st.sidebar.progress(labeled / max(total, 1), text=f"Labeled: {labeled}/{total}")

    # Filter options
    filter_mode = st.sidebar.radio(
        "Show models:",
        ["All", "Unlabeled only", "Labeled only"],
        index=1,
    )

    if filter_mode == "Unlabeled only":
        mask = ~df["file"].apply(lambda f: f in labels)
        df_filtered = df[mask]
    elif filter_mode == "Labeled only":
        mask = df["file"].apply(lambda f: f in labels)
        df_filtered = df[mask]
    else:
        df_filtered = df

    if len(df_filtered) == 0:
        st.info("No models match the current filter.")
        st.stop()

    # Model selector
    model_idx = st.sidebar.number_input(
        "Model index", min_value=0, max_value=len(df_filtered) - 1, value=0, step=1
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Keyboard shortcuts:**")
    st.sidebar.markdown("- Use the index spinner to navigate")
    st.sidebar.markdown("- Click 'Save & Next' to advance")

    # --------------- Main: Current Model ---------------
    row = df_filtered.iloc[model_idx]
    model_file = row["file"]
    model_id = model_file.split("_step_")[0] if "_step_" in model_file else model_file.replace(".step", "")

    st.header(f"Model: {model_file}")

    # Two-column layout: 3D view + features
    col_3d, col_features = st.columns([1, 1])

    with col_3d:
        st.subheader("3D Preview")
        step_path = find_step_file(model_id)
        if step_path:
            stl_path = get_stl_path(step_path)
            if stl_path:
                render_3d_model(stl_path)
            else:
                st.warning("Could not convert STEP to STL.")
        else:
            st.warning(f"STEP file not found for: {model_id}")

    with col_features:
        st.subheader("Auto-Detected Features")

        # Geometry metrics
        geo_cols = ["volume", "surface_area", "bbox_dx", "bbox_dy", "bbox_dz",
                     "compactness", "aspect_ratio"]
        geo_data = {c: row.get(c, "N/A") for c in geo_cols}
        st.dataframe(pd.DataFrame(geo_data, index=["Value"]).T.rename(columns={"Value": "Metric"}),
                      use_container_width=True)

        # Topology
        topo_cols = ["num_faces", "num_edges", "num_solids", "num_shells"]
        c1, c2, c3, c4 = st.columns(4)
        for col_ui, col_name in zip([c1, c2, c3, c4], topo_cols):
            col_ui.metric(col_name.replace("num_", "").title(), int(row.get(col_name, 0)))

        # Auto DFM flags
        st.markdown("**Auto DFM Flags:**")
        dfm_cols = [c for c in row.index if c.startswith("dfm_")]
        flag_data = {c.replace("dfm_", ""): ("YES" if row[c] == 1 else ("NO" if row[c] == 0 else row[c]))
                     for c in dfm_cols}
        st.dataframe(pd.DataFrame(flag_data, index=["Status"]).T, use_container_width=True)

    # --------------- Expert Labeling Form ---------------
    st.markdown("---")
    st.header("Expert Annotation")

    # Load existing label if any
    existing = labels.get(model_file, {})

    with st.form(key=f"label_form_{model_file}"):
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("Manufacturing Assessment")

            # Overall manufacturability rating
            rating = st.slider(
                "Overall Manufacturability (1=Very Hard, 5=Very Easy)",
                min_value=1, max_value=5,
                value=existing.get("manufacturability_rating", 3),
            )

            # Suitable manufacturing processes
            suitable_processes = st.multiselect(
                "Suitable Manufacturing Processes",
                MANUFACTURING_PROCESSES,
                default=existing.get("suitable_processes", []),
            )

            # Primary recommended process
            primary_process = st.selectbox(
                "Primary Recommended Process",
                [""] + MANUFACTURING_PROCESSES,
                index=(MANUFACTURING_PROCESSES.index(existing["primary_process"]) + 1
                       if existing.get("primary_process") in MANUFACTURING_PROCESSES else 0),
            )

            # Difficulty and cost
            difficulty = st.select_slider(
                "Manufacturing Difficulty",
                options=DIFFICULTY_LEVELS,
                value=existing.get("difficulty", "Moderate"),
            )

            cost_tier = st.select_slider(
                "Estimated Cost Tier",
                options=COST_TIERS,
                value=existing.get("cost_tier", "Medium"),
            )

        with col_right:
            st.subheader("DFM Issues Identified")

            existing_issues = existing.get("dfm_issues", [])
            selected_issues = []
            for issue_key, issue_desc in DFM_ISSUES.items():
                checked = st.checkbox(
                    issue_desc,
                    value=issue_key in existing_issues,
                    key=f"issue_{model_file}_{issue_key}",
                )
                if checked:
                    selected_issues.append(issue_key)

        # Full-width fields
        st.subheader("Additional Notes")

        col_note1, col_note2 = st.columns(2)
        with col_note1:
            design_changes = st.text_area(
                "Suggested Design Changes",
                value=existing.get("design_changes", ""),
                height=100,
                placeholder="e.g., Add 1° draft to all vertical faces, increase wall thickness to 2mm...",
            )
        with col_note2:
            notes = st.text_area(
                "General Notes",
                value=existing.get("notes", ""),
                height=100,
                placeholder="Any additional observations about the part...",
            )

        # Confidence
        confidence = st.slider(
            "Label Confidence (how sure are you about this assessment?)",
            min_value=1, max_value=5,
            value=existing.get("confidence", 3),
        )

        # Annotator name
        annotator = st.text_input(
            "Your Name / ID",
            value=existing.get("annotator", st.session_state.get("annotator_name", "")),
        )

        # Submit buttons
        col_save, col_skip, col_flag = st.columns(3)
        save_next = col_save.form_submit_button("Save & Next", type="primary")
        save_only = col_skip.form_submit_button("Save")
        flag_review = col_flag.form_submit_button("Flag for Review")

    # Handle form submission
    if save_next or save_only or flag_review:
        label_entry = {
            "model_file": model_file,
            "manufacturability_rating": rating,
            "suitable_processes": suitable_processes,
            "primary_process": primary_process if primary_process else None,
            "difficulty": difficulty,
            "cost_tier": cost_tier,
            "dfm_issues": selected_issues,
            "design_changes": design_changes,
            "notes": notes,
            "confidence": confidence,
            "annotator": annotator,
            "flagged_for_review": flag_review,
            "timestamp": datetime.now().isoformat(),
        }

        labels[model_file] = label_entry
        save_labels(labels)

        st.session_state["annotator_name"] = annotator
        st.success(f"Label saved for {model_file}!")

        if save_next and model_idx < len(df_filtered) - 1:
            st.rerun()

    # --------------- Sidebar: Export ---------------
    st.sidebar.markdown("---")
    st.sidebar.header("Export")

    if st.sidebar.button("Export Labels to CSV"):
        if labels:
            export_labels_to_csv(labels)
            st.sidebar.success("Exported to expert_labels.csv")
        else:
            st.sidebar.warning("No labels to export.")

    if st.sidebar.button("Merge with Features CSV"):
        if labels:
            merge_labels_with_features(labels, df)
            st.sidebar.success("Saved to dfm_features_labeled.csv")
        else:
            st.sidebar.warning("No labels to merge.")

    # Stats
    st.sidebar.markdown("---")
    st.sidebar.header("Label Statistics")
    if labels:
        ratings = [v["manufacturability_rating"] for v in labels.values() if "manufacturability_rating" in v]
        if ratings:
            st.sidebar.metric("Avg Rating", f"{np.mean(ratings):.1f}")
        issues_flat = [i for v in labels.values() for i in v.get("dfm_issues", [])]
        if issues_flat:
            issue_counts = pd.Series(issues_flat).value_counts().head(5)
            st.sidebar.markdown("**Top Issues:**")
            for issue, count in issue_counts.items():
                st.sidebar.markdown(f"- {issue}: {count}")


def export_labels_to_csv(labels: dict):
    """Export labels to a flat CSV."""
    rows = []
    for model_file, label in labels.items():
        flat = {
            "file": model_file,
            "manufacturability_rating": label.get("manufacturability_rating"),
            "primary_process": label.get("primary_process"),
            "difficulty": label.get("difficulty"),
            "cost_tier": label.get("cost_tier"),
            "confidence": label.get("confidence"),
            "annotator": label.get("annotator"),
            "flagged_for_review": label.get("flagged_for_review", False),
            "num_issues": len(label.get("dfm_issues", [])),
            "suitable_processes": "|".join(label.get("suitable_processes", [])),
            "design_changes": label.get("design_changes", ""),
            "notes": label.get("notes", ""),
        }
        # One-hot encode DFM issues
        for issue_key in DFM_ISSUES:
            flat[f"expert_{issue_key}"] = int(issue_key in label.get("dfm_issues", []))
        rows.append(flat)

    pd.DataFrame(rows).to_csv(DATA_DIR / "expert_labels.csv", index=False)


def merge_labels_with_features(labels: dict, features_df: pd.DataFrame):
    """Merge expert labels with auto-extracted features into one training CSV."""
    # Export labels first
    export_labels_to_csv(labels)
    labels_df = pd.read_csv(DATA_DIR / "expert_labels.csv")

    merged = features_df.merge(labels_df, on="file", how="inner")
    merged.to_csv(DATA_DIR / "dfm_features_labeled.csv", index=False)
    return merged


if __name__ == "__main__":
    main()
