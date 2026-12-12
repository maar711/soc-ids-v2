"""Smoke-test the complete SOC IDS v2 package.

Run with:
    python verify.py
"""
from __future__ import annotations

import os
import sys
import time

import pandas as pd

import features as featlib
from predict import SocIDSModel

BASE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(BASE, "soc_ids_v2", "examples")
failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        failures.append(name)


def main() -> int:
    print("=" * 70)
    print("SOC IDS v2 verification")
    print("=" * 70)

    model = SocIDSModel.load()
    bundle = model.bundle

    check("model loaded", bundle is not None)
    check(
        "no leaky columns in model features",
        not (set(bundle.get("feature_names", [])) & set(featlib.LEAKY_COLUMNS)),
        f"{len(bundle.get('feature_names', []))} features",
    )
    check(
        "feature count matches",
        len(bundle.get("feature_names", [])) == len(featlib.FEATURE_NAMES),
    )
    check("binary model present", bundle.get("binary_model") is not None)
    check("multiclass model present", bundle.get("multi_model") is not None)
    check("threshold is set", 0.0 < float(bundle.get("threshold", 0.0)) < 1.0)

    # ── Example predictions ──────────────────────────────────────────
    normal_df = pd.read_csv(os.path.join(EXAMPLES, "sample_normal.csv"))
    attack_df = pd.read_csv(os.path.join(EXAMPLES, "sample_attack.csv"))
    normal_pred = model.predict_dataframe(normal_df)
    attack_pred = model.predict_dataframe(attack_df)

    normal_fp = int(normal_pred["is_attack"].sum())
    attack_tp = int(attack_pred["is_attack"].sum())
    check("normal examples not flagged", normal_fp == 0, f"{normal_fp} false positives")
    check(
        "attack examples detected",
        attack_tp >= max(1, int(len(attack_pred) * 0.8)),
        f"{attack_tp}/{len(attack_pred)} detected",
    )
    detected = attack_pred[attack_pred["is_attack"]]
    check(
        "detected attacks have types",
        len(detected) > 0 and detected["attack_type"].ne("none").all(),
        ", ".join(sorted(detected["attack_type"].unique())),
    )

    # ── Flask API ────────────────────────────────────────────────────
    try:
        import app as flask_app

        client = flask_app.app.test_client()
        status = client.get("/api/status")
        check("GET /api/status", status.status_code == 200 and status.get_json().get("status") == "ready")
        feats = client.get("/api/features")
        check("GET /api/features", feats.status_code == 200 and len(feats.get_json()) > 0)
        sample = attack_df.iloc[0].to_dict()
        pred = client.post(
            "/api/predict",
            json={"threshold": float(bundle.get("threshold", 0.7)), "features": sample},
        )
        pred_json = pred.get_json() or {}
        check(
            "POST /api/predict",
            pred.status_code == 200 and pred_json.get("is_attack") is True,
            str(pred_json.get("attack_type")),
        )
        metrics = client.post("/api/metrics", json={"threshold": float(bundle.get("threshold", 0.7))})
        check("POST /api/metrics", metrics.status_code == 200 and "fpr" in metrics.get_json())
        atk = client.get("/api/attack-stats")
        check("GET /api/attack-stats", atk.status_code == 200)
    except Exception as exc:  # noqa: BLE001
        check("Flask API", False, str(exc))

    # ── Live capture ─────────────────────────────────────────────────
    try:
        import live_capture

        now = time.time()
        flow = {
            "src_ip": "10.0.0.1", "dst_ip": "10.0.0.2",
            "src_port": "54321", "dst_port": "80", "protocol": "TCP",
            "start_time": now - 1.0, "last_time": now,
            "ipkt": 10, "ibyt": 1000, "opkt": 0, "obyt": 0,
            "fwd": 10, "bwd": 0, "flags": {"S", "A", "P"},
        }
        live_result = live_capture.analyze_flow(bundle, flow, float(bundle.get("threshold", 0.7)))
        check(
            "live_capture.analyze_flow",
            "is_anomaly" in live_result and "attack_type" in live_result,
            live_result.get("attack_type_ar", ""),
        )
    except Exception as exc:  # noqa: BLE001
        check("live_capture.analyze_flow", False, str(exc))

    # ── SOC integration ───────────────────────────────────────────────
    try:
        import soc_integrations

        event = attack_df.iloc[0].to_dict()
        event.update({"src_ip": event.get("sa"), "dst_ip": event.get("da")})
        soc_result = soc_integrations._predict_event(bundle, event, float(bundle.get("threshold", 0.7)))
        check(
            "soc_integrations._predict_event",
            "is_anomaly" in soc_result and "attack_type" in soc_result,
            soc_result.get("attack_type_ar", ""),
        )
    except Exception as exc:  # noqa: BLE001
        check("soc_integrations._predict_event", False, str(exc))

    print("=" * 70)
    if failures:
        print(f"FAILED: {len(failures)} check(s): {', '.join(failures)}")
        return 1
    print("All verification checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
