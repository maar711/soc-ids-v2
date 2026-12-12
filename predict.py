"""Standalone inference interface for SOC IDS v2.

Examples
--------
CLI:
    python predict.py --input flows.csv --output predictions.csv
    python predict.py --input flow.json --format json

Python:
    from predict import SocIDSModel
    model = SocIDSModel.load("soc_ids_v2/model.joblib")
    model.predict_one({...raw flow fields...})
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

import joblib
import pandas as pd

import features as featlib

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "soc_ids_v2", "model.joblib")
FALLBACK_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "soc_model_ensemble.joblib")


class SocIDSModel:
    def __init__(self, bundle: Mapping[str, Any]):
        self.bundle = bundle
        self.threshold = float(bundle.get("threshold", 0.5))
        self.feature_names = list(bundle.get("feature_names", featlib.FEATURE_NAMES))

    @classmethod
    def load(cls, path: str | None = None) -> "SocIDSModel":
        model_path = path or (DEFAULT_MODEL if os.path.exists(DEFAULT_MODEL) else FALLBACK_MODEL)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        return cls(joblib.load(model_path))

    def predict_one(self, raw: Mapping[str, Any], threshold: float | None = None) -> dict[str, Any]:
        return self.predict_many([raw], threshold=threshold)[0]

    def predict_many(
        self, rows: Iterable[Mapping[str, Any]], threshold: float | None = None
    ) -> list[dict[str, Any]]:
        return featlib.predict_bundle(self.bundle, rows, threshold if threshold is not None else self.threshold)

    def predict_dataframe(
        self, df: pd.DataFrame, threshold: float | None = None
    ) -> pd.DataFrame:
        rows = df.to_dict(orient="records")
        preds = self.predict_many(rows, threshold=threshold)
        out = pd.DataFrame(preds)
        return pd.concat([df.reset_index(drop=True), out], axis=1)


def _read_input(path: str) -> list[dict[str, Any]]:
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            if "rows" in data and isinstance(data["rows"], list):
                return data["rows"]
            return [data]
        if isinstance(data, list):
            return data
        raise ValueError("JSON input must be an object, a list, or {'rows': [...]}.")
    df = pd.read_csv(path)
    return df.to_dict(orient="records")


def _write_output(preds: list[dict[str, Any]], path: str, fmt: str) -> None:
    out = pd.DataFrame(preds)
    if fmt == "json":
        if path:
            out.to_json(path, orient="records", indent=2, force_ascii=False)
        else:
            print(out.to_json(orient="records", indent=2, force_ascii=False))
    else:
        if path:
            out.to_csv(path, index=False, encoding="utf-8-sig")
        else:
            print(out.to_csv(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="SOC IDS v2 inference")
    parser.add_argument("--input", required=True, help="CSV or JSON file")
    parser.add_argument("--output", default="", help="Output CSV/JSON path (optional)")
    parser.add_argument("--format", choices=["csv", "json"], default="csv")
    parser.add_argument("--threshold", type=float, default=None, help="Override the model decision threshold")
    parser.add_argument("--model", default=None, help="Path to model.joblib")
    args = parser.parse_args()

    model = SocIDSModel.load(args.model)
    rows = _read_input(args.input)
    preds = model.predict_many(rows, threshold=args.threshold)
    _write_output(preds, args.output, args.format)
    if args.output:
        print(f"Wrote {len(preds):,} predictions to {args.output}")


if __name__ == "__main__":
    main()
