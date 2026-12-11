#!/usr/bin/env python3
"""Quantitative POC scorecard comparing predicted burn scars against USGS/MTBS perimeter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd


def compute_iou_scorecard(predicted_path: Path, mtbs_path: Path, provenance_path: Path | None = None) -> dict:
    pred = gpd.read_parquet(predicted_path) if predicted_path.suffix == ".parquet" else gpd.read_file(predicted_path)
    truth = gpd.read_parquet(mtbs_path) if mtbs_path.suffix == ".parquet" else gpd.read_file(mtbs_path)

    # Project both to UTM Zone 4N (Maui metric CRS) for accurate area calculations
    pred_m = pred.to_crs("EPSG:32604")
    truth_m = truth.to_crs("EPSG:32604")

    p_geom = pred_m.geometry.union_all()
    t_geom = truth_m.geometry.union_all()

    inter_area = p_geom.intersection(t_geom).area if (not p_geom.is_empty and not t_geom.is_empty) else 0.0
    union_area = p_geom.union(t_geom).area if (not p_geom.is_empty or not t_geom.is_empty) else 1.0
    pred_area = p_geom.area
    truth_area = t_geom.area

    iou = inter_area / union_area if union_area > 0 else 0.0
    precision = inter_area / pred_area if pred_area > 0 else 0.0
    recall = inter_area / truth_area if truth_area > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    scorecard = {
        "iou": round(iou, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "predicted_acres": round(pred_area / 4046.8564, 2),
        "mtbs_acres": round(truth_area / 4046.8564, 2),
    }

    if provenance_path and provenance_path.is_file():
        prov = json.loads(provenance_path.read_text(encoding="utf-8"))
        scorecard["compute"] = prov.get("compute", {})
        scorecard["summary"] = prov.get("summary", {})
        scorecard["total_artifact_bytes"] = sum(
            a.get("sizeBytes", 0) for a in prov.get("artifacts", {}).values()
        )
    return scorecard


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predicted burn scars vs USGS/MTBS")
    parser.add_argument("--predicted", type=Path, required=True, help="Path to burn_scars.parquet")
    parser.add_argument("--mtbs", type=Path, required=True, help="Path to USGS/MTBS ground-truth polygon file")
    parser.add_argument("--provenance", type=Path, default=None, help="Optional provenance.json")
    args = parser.parse_args()

    result = compute_iou_scorecard(args.predicted, args.mtbs, args.provenance)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
