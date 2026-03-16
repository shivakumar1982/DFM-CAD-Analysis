"""
DFM Feature Extractor for STEP CAD Models
==========================================
Parses STEP files using CadQuery/OpenCASCADE and extracts
manufacturing-relevant geometric features for ML training.

Usage:
    python dfm_feature_extractor.py --input_dir abc_0000_step --output features.csv --limit 100
"""

import argparse
import csv
import math
import os
import sys
import traceback
from pathlib import Path
from collections import Counter

import numpy as np
from tqdm import tqdm

# OpenCASCADE imports via CadQuery's OCP bindings
from OCP.STEPControl import STEPControl_Reader
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.BRepBndLib import BRepBndLib
from OCP.Bnd import Bnd_Box
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_SOLID, TopAbs_SHELL
from OCP.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
from OCP.GeomAbs import (
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Cone,
    GeomAbs_Sphere,
    GeomAbs_Torus,
    GeomAbs_BSplineSurface,
    GeomAbs_BezierSurface,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_OffsetSurface,
    GeomAbs_OtherSurface,
    GeomAbs_Line,
    GeomAbs_Circle,
    GeomAbs_Ellipse,
    GeomAbs_BSplineCurve,
    GeomAbs_BezierCurve,
    GeomAbs_OtherCurve,
)
from OCP.TopoDS import TopoDS


# ---------------------------------------------------------------------------
# STEP file loader
# ---------------------------------------------------------------------------

def load_step(filepath: str):
    """Load a STEP file and return the root shape."""
    reader = STEPControl_Reader()
    status = reader.ReadFile(str(filepath))
    if status != 1:  # IFSelect_RetDone
        raise RuntimeError(f"Failed to read STEP file: {filepath} (status={status})")
    reader.TransferRoots()
    return reader.OneShape()


# ---------------------------------------------------------------------------
# Feature extraction helpers
# ---------------------------------------------------------------------------

def get_bounding_box(shape):
    """Return bounding box dimensions (dx, dy, dz) and diagonal."""
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    dx = xmax - xmin
    dy = ymax - ymin
    dz = zmax - zmin
    diagonal = math.sqrt(dx**2 + dy**2 + dz**2)
    return dx, dy, dz, diagonal


def get_volume_and_area(shape):
    """Return volume and surface area of the shape."""
    props = GProp_GProps()

    BRepGProp.VolumeProperties_s(shape, props)
    volume = props.Mass()

    props_surf = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, props_surf)
    area = props_surf.Mass()

    return volume, area


def count_topology(shape):
    """Count solids, shells, faces, and edges."""
    counts = {}
    for name, topo_type in [
        ("num_solids", TopAbs_SOLID),
        ("num_shells", TopAbs_SHELL),
        ("num_faces", TopAbs_FACE),
        ("num_edges", TopAbs_EDGE),
    ]:
        explorer = TopExp_Explorer(shape, topo_type)
        count = 0
        while explorer.More():
            count += 1
            explorer.Next()
        counts[name] = count
    return counts


def classify_faces(shape):
    """Classify each face by surface type and collect radii for cylindrical faces."""
    surface_type_map = {
        GeomAbs_Plane: "plane",
        GeomAbs_Cylinder: "cylinder",
        GeomAbs_Cone: "cone",
        GeomAbs_Sphere: "sphere",
        GeomAbs_Torus: "torus",
        GeomAbs_BSplineSurface: "bspline",
        GeomAbs_BezierSurface: "bezier",
        GeomAbs_SurfaceOfRevolution: "revolution",
        GeomAbs_SurfaceOfExtrusion: "extrusion",
        GeomAbs_OffsetSurface: "offset",
        GeomAbs_OtherSurface: "other",
    }

    face_counts = Counter()
    cylinder_radii = []
    cone_half_angles = []

    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face_s(explorer.Current())
        surf = BRepAdaptor_Surface(face, True)
        stype = surf.GetType()
        label = surface_type_map.get(stype, "unknown")
        face_counts[label] += 1

        if stype == GeomAbs_Cylinder:
            cyl = surf.Cylinder()
            cylinder_radii.append(cyl.Radius())
        elif stype == GeomAbs_Cone:
            cone = surf.Cone()
            cone_half_angles.append(math.degrees(cone.SemiAngle()))

        explorer.Next()

    return face_counts, cylinder_radii, cone_half_angles


def classify_edges(shape):
    """Classify each edge by curve type."""
    curve_type_map = {
        GeomAbs_Line: "line",
        GeomAbs_Circle: "circle",
        GeomAbs_Ellipse: "ellipse",
        GeomAbs_BSplineCurve: "bspline",
        GeomAbs_BezierCurve: "bezier",
        GeomAbs_OtherCurve: "other",
    }

    edge_counts = Counter()
    circle_radii = []

    explorer = TopExp_Explorer(shape, TopAbs_EDGE)
    while explorer.More():
        edge = TopoDS.Edge_s(explorer.Current())
        try:
            curve = BRepAdaptor_Curve(edge)
            ctype = curve.GetType()
            label = curve_type_map.get(ctype, "other")
            edge_counts[label] += 1

            if ctype == GeomAbs_Circle:
                circ = curve.Circle()
                circle_radii.append(circ.Radius())
        except Exception:
            edge_counts["degenerate"] += 1

        explorer.Next()

    return edge_counts, circle_radii


def compute_compactness(volume, area):
    """Compactness = how close to a sphere. Sphere = 1.0."""
    if area <= 0:
        return 0.0
    return (math.pi ** (1 / 3) * (6 * volume) ** (2 / 3)) / area


def compute_aspect_ratio(dx, dy, dz):
    """Ratio of longest to shortest bounding box dimension."""
    dims = sorted([dx, dy, dz])
    if dims[0] <= 1e-9:
        return float("inf")
    return dims[2] / dims[0]


def compute_flatness(dx, dy, dz):
    """Ratio of shortest to middle bounding box dimension."""
    dims = sorted([dx, dy, dz])
    if dims[1] <= 1e-9:
        return 0.0
    return dims[0] / dims[1]


def compute_elongation(dx, dy, dz):
    """Ratio of middle to longest bounding box dimension."""
    dims = sorted([dx, dy, dz])
    if dims[2] <= 1e-9:
        return 0.0
    return dims[1] / dims[2]


# ---------------------------------------------------------------------------
# DFM heuristic flags
# ---------------------------------------------------------------------------

def dfm_flags(features: dict) -> dict:
    """
    Apply rule-based DFM heuristic checks.
    These produce binary/numeric flags useful as ML labels or features.
    """
    flags = {}

    # Thin-wall risk: very high aspect ratio
    flags["dfm_high_aspect_ratio"] = int(features.get("aspect_ratio", 0) > 10)

    # Has holes: cylindrical faces suggest drilled holes
    flags["dfm_has_holes"] = int(features.get("face_cylinder", 0) > 0)
    flags["dfm_num_holes"] = features.get("face_cylinder", 0)

    # Small hole risk: holes with very small radius (< 1mm)
    min_hole_r = features.get("min_cylinder_radius", float("inf"))
    flags["dfm_small_holes"] = int(min_hole_r < 1.0 if min_hole_r != float("inf") else False)

    # Deep hole risk: approximated by high hole count + elongated shape
    flags["dfm_potential_deep_holes"] = int(
        features.get("face_cylinder", 0) > 2 and features.get("aspect_ratio", 0) > 3
    )

    # Undercut risk: toroidal or cone faces
    flags["dfm_has_undercut_risk"] = int(
        features.get("face_torus", 0) > 0 or features.get("face_cone", 0) > 0
    )

    # Draft angle presence from cone faces
    flags["dfm_has_draft_angles"] = int(features.get("face_cone", 0) > 0)

    # Complexity score: total faces + edges normalized
    total_faces = features.get("num_faces", 0)
    total_edges = features.get("num_edges", 0)
    flags["dfm_complexity_score"] = total_faces + total_edges

    # Freeform surface presence (hard to machine)
    freeform = features.get("face_bspline", 0) + features.get("face_bezier", 0)
    flags["dfm_has_freeform_surfaces"] = int(freeform > 0)
    flags["dfm_freeform_ratio"] = round(freeform / max(total_faces, 1), 4)

    # Multi-body: multiple solids may need assembly
    flags["dfm_multi_body"] = int(features.get("num_solids", 0) > 1)

    return flags


# ---------------------------------------------------------------------------
# Main extraction pipeline
# ---------------------------------------------------------------------------

def extract_features(filepath: str) -> dict:
    """Extract all DFM-relevant features from a single STEP file."""
    shape = load_step(filepath)
    features = {"file": os.path.basename(filepath)}

    # Bounding box
    dx, dy, dz, diag = get_bounding_box(shape)
    features["bbox_dx"] = round(dx, 4)
    features["bbox_dy"] = round(dy, 4)
    features["bbox_dz"] = round(dz, 4)
    features["bbox_diagonal"] = round(diag, 4)

    # Volume & surface area
    volume, area = get_volume_and_area(shape)
    features["volume"] = round(volume, 6)
    features["surface_area"] = round(area, 4)

    # Shape descriptors
    features["compactness"] = round(compute_compactness(volume, area), 6)
    features["aspect_ratio"] = round(compute_aspect_ratio(dx, dy, dz), 4)
    features["flatness"] = round(compute_flatness(dx, dy, dz), 4)
    features["elongation"] = round(compute_elongation(dx, dy, dz), 4)
    features["volume_to_bbox"] = round(volume / max(dx * dy * dz, 1e-12), 6)

    # Topology counts
    topo = count_topology(shape)
    features.update(topo)

    # Face classification
    face_counts, cyl_radii, cone_angles = classify_faces(shape)
    for ftype in ["plane", "cylinder", "cone", "sphere", "torus",
                   "bspline", "bezier", "revolution", "extrusion", "offset", "other"]:
        features[f"face_{ftype}"] = face_counts.get(ftype, 0)

    # Cylinder (hole) radius stats
    if cyl_radii:
        features["min_cylinder_radius"] = round(min(cyl_radii), 4)
        features["max_cylinder_radius"] = round(max(cyl_radii), 4)
        features["mean_cylinder_radius"] = round(np.mean(cyl_radii), 4)
        features["std_cylinder_radius"] = round(np.std(cyl_radii), 4)
    else:
        features["min_cylinder_radius"] = None
        features["max_cylinder_radius"] = None
        features["mean_cylinder_radius"] = None
        features["std_cylinder_radius"] = None

    # Cone angle stats (draft angles)
    if cone_angles:
        features["min_cone_angle"] = round(min(cone_angles), 4)
        features["max_cone_angle"] = round(max(cone_angles), 4)
        features["mean_cone_angle"] = round(np.mean(cone_angles), 4)
    else:
        features["min_cone_angle"] = None
        features["max_cone_angle"] = None
        features["mean_cone_angle"] = None

    # Edge classification
    edge_counts, circ_radii = classify_edges(shape)
    for etype in ["line", "circle", "ellipse", "bspline", "bezier", "other", "degenerate"]:
        features[f"edge_{etype}"] = edge_counts.get(etype, 0)

    # Circular edge (fillet/chamfer) radius stats
    if circ_radii:
        features["min_circle_radius"] = round(min(circ_radii), 4)
        features["max_circle_radius"] = round(max(circ_radii), 4)
        features["mean_circle_radius"] = round(np.mean(circ_radii), 4)
    else:
        features["min_circle_radius"] = None
        features["max_circle_radius"] = None
        features["mean_circle_radius"] = None

    # DFM heuristic flags
    flags = dfm_flags(features)
    features.update(flags)

    return features


def find_step_files(input_dir: str, limit: int = 0) -> list:
    """Recursively find all .step files in the directory."""
    step_files = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            if f.lower().endswith(".step") or f.lower().endswith(".stp"):
                step_files.append(os.path.join(root, f))
                if limit and len(step_files) >= limit:
                    return step_files
    return step_files


def main():
    parser = argparse.ArgumentParser(description="Extract DFM features from STEP CAD models")
    parser.add_argument("--input_dir", required=True, help="Directory containing STEP files")
    parser.add_argument("--output", default="dfm_features.csv", help="Output CSV path")
    parser.add_argument("--limit", type=int, default=0, help="Max files to process (0 = all)")
    args = parser.parse_args()

    step_files = find_step_files(args.input_dir, args.limit)
    print(f"Found {len(step_files)} STEP files")

    if not step_files:
        print("No STEP files found. Check your input directory.")
        sys.exit(1)

    results = []
    errors = []

    for filepath in tqdm(step_files, desc="Extracting features"):
        try:
            features = extract_features(filepath)
            results.append(features)
        except Exception as e:
            errors.append({"file": filepath, "error": str(e)})

    # Write results to CSV
    if results:
        fieldnames = list(results[0].keys())
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"\nSaved {len(results)} feature vectors to: {args.output}")
    else:
        print("\nNo features extracted.")

    if errors:
        err_path = args.output.replace(".csv", "_errors.csv")
        with open(err_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "error"])
            writer.writeheader()
            writer.writerows(errors)
        print(f"Logged {len(errors)} errors to: {err_path}")

    # Print summary statistics
    if results:
        print("\n--- Feature Summary ---")
        print(f"  Models processed: {len(results)}")
        print(f"  Errors: {len(errors)}")
        vols = [r["volume"] for r in results if r["volume"] and r["volume"] > 0]
        if vols:
            print(f"  Volume range: {min(vols):.4f} - {max(vols):.4f}")
        faces = [r["num_faces"] for r in results]
        print(f"  Face count range: {min(faces)} - {max(faces)}")
        hole_models = sum(1 for r in results if r["dfm_has_holes"])
        print(f"  Models with holes: {hole_models} ({100*hole_models/len(results):.1f}%)")
        freeform = sum(1 for r in results if r["dfm_has_freeform_surfaces"])
        print(f"  Models with freeform surfaces: {freeform} ({100*freeform/len(results):.1f}%)")


if __name__ == "__main__":
    main()
