# DFM-CAD-Analysis

ML pipeline for analyzing **Design for Manufacturing (DFM)** of 3D CAD models using the [ABC Dataset](https://deep-geometry.github.io/abc-dataset/).

## Overview

This project extracts geometric features from STEP CAD files and trains ML models to predict manufacturability, detect DFM issues, and classify manufacturing complexity.

## Pipeline

```
STEP files → Feature Extraction → ML Training → Inference / Expert Labeling
```

### 1. Feature Extraction (`dfm_feature_extractor.py`)
Parses STEP files using OpenCASCADE (via CadQuery) and extracts 55 features:
- Bounding box, volume, surface area
- Shape descriptors (compactness, aspect ratio, flatness)
- Face classification (planar, cylindrical, conical, spherical, toroidal, freeform)
- Edge classification and radius statistics
- Rule-based DFM flags (thin walls, holes, undercuts, draft angles)

### 2. ML Training (`dfm_training_pipeline.py`)
Trains 3 model types:
- **Manufacturability Score** (regression) — composite 0-100 score
- **DFM Issue Detection** (multi-label) — 8 binary DFM flags
- **Complexity Classification** (multi-class) — low / medium / high

### 3. Expert Labeling (`dfm_labeling_tool.py`)
Streamlit web app for manufacturing engineers to annotate:
- Manufacturability rating (1-5)
- Suitable manufacturing processes (CNC, injection molding, 3D printing, etc.)
- 15 specific DFM issue categories
- Difficulty level and cost tier
- Design change suggestions

### 4. Retrain with Expert Labels (`dfm_retrain_with_expert_labels.py`)
Trains 5 expert-supervised models:
- Expert manufacturability rating
- Expert DFM issue detection (15 labels)
- Manufacturing difficulty
- Cost tier prediction
- Process recommendation

## Setup

```bash
# Create virtual environment
python -m venv dfm_env
source dfm_env/Scripts/activate  # Windows
# source dfm_env/bin/activate    # Linux/Mac

# Install dependencies
pip install cadquery pandas numpy tqdm scikit-learn xgboost joblib streamlit trimesh pyvista
```

## Usage

```bash
# 1. Download ABC Dataset (first chunk, ~1.5GB)
# See: https://deep-geometry.github.io/abc-dataset/

# 2. Extract features
python dfm_feature_extractor.py --input_dir abc_0000_step --output dfm_features.csv --limit 500

# 3. Train models
python dfm_training_pipeline.py --input dfm_features.csv --output_dir models --tune

# 4. Run inference on new parts
python models/dfm_inference.py --feature_csv new_features.csv

# 5. Launch expert labeling tool
streamlit run dfm_labeling_tool.py

# 6. Retrain with expert labels
python dfm_retrain_with_expert_labels.py --input dfm_features_labeled.csv
```

## Dataset

Uses the [ABC Dataset](https://deep-geometry.github.io/abc-dataset/) — 1M+ parametric CAD models from Onshape.

## Requirements

- Python 3.10+
- CadQuery (OpenCASCADE bindings)
- scikit-learn, XGBoost
- Streamlit (for labeling tool)
- 7-Zip (for extracting dataset)
