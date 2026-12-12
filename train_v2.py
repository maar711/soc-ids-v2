"""Train SOC IDS v2: binary LightGBM + attack-type LightGBM + IsolationForest.

The script consumes ``cache/features.parquet`` produced by ``prepare_data.py``.
It writes a complete, app-compatible bundle to ``soc_model_ensemble.joblib``
and exports a standalone package under ``soc_ids_v2/``.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from features import (
    ATTACK_CLASS_NAMES,
    CLASS_INFO,
    CLASS_NAMES,
    FEATURE_NAMES,
    FEATURE_SCHEMA,
    LEAKY_COLUMNS,
    build_pandas_features,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(BASE_DIR, "cache", "features.parquet")
OUT_DIR = os.path.join(BASE_DIR, "soc_ids_v2")
ROOT_BUNDLE = os.path.join(BASE_DIR, "soc_model_ensemble.joblib")


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj).__name__)


def _safe_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def choose_threshold(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.001) -> float:
    """Pick the highest-recall threshold whose FPR is <= target_fpr."""
    y_true = np.asarray(y_true).astype(np.int8)
    scores = np.asarray(scores).astype(np.float64)
    order = np.argsort(scores)[::-1]
    y = y_true[order]
    s = scores[order]
    total_pos = max(1, int(y.sum()))
    total_neg = max(1, int(len(y) - y.sum()))
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    fpr = fp / total_neg
    recall = tp / total_pos
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        idx = int(np.argmin(fpr))
    else:
        idx = int(valid[np.argmax(recall[valid])])
    return float(s[idx])


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(np.int8)
    scores = np.asarray(scores).astype(np.float64)
    y_pred = (scores >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    pr_auc = average_precision_score(y_true, scores)
    roc_auc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) > 1 else 0.0
    return {
        "threshold": round(float(threshold), 6),
        "accuracy": round(float(accuracy), 6),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1_score": round(float(f1), 6),
        "specificity": round(float(specificity), 6),
        "fpr": round(float(fpr), 6),
        "fnr": round(float(fnr), 6),
        "pr_auc": round(float(pr_auc), 6),
        "roc_auc": round(float(roc_auc), 6),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "total_samples": int(len(y_true)),
        "normal_samples": int((y_true == 0).sum()),
        "anomaly_samples": int((y_true == 1).sum()),
    }


def threshold_curve(y_true: np.ndarray, scores: np.ndarray, points: int = 100) -> list[dict[str, float]]:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    idx = np.linspace(0, len(thresholds) - 1, min(points, len(thresholds))).astype(int)
    out = []
    for i in idx:
        out.append(
            {
                "threshold": round(float(thresholds[i]), 6),
                "precision": round(float(precision[i]), 6),
                "recall": round(float(recall[i]), 6),
            }
        )
    return out


def multiclass_metrics(
    y_true_codes: np.ndarray,
    y_pred_codes: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    labels = list(range(len(class_names)))
    report = classification_report(
        y_true_codes,
        y_pred_codes,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_codes, y_pred_codes, labels=labels)
    per_class = {}
    for name in class_names:
        row = report.get(name, {})
        per_class[name] = {
            "precision": round(float(row.get("precision", 0.0)), 6),
            "recall": round(float(row.get("recall", 0.0)), 6),
            "f1": round(float(row.get("f1-score", 0.0)), 6),
            "support": int(row.get("support", 0)),
        }
    return {
        "accuracy": round(float(accuracy_score(y_true_codes, y_pred_codes)), 6),
        "macro_f1": round(float(f1_score(y_true_codes, y_pred_codes, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true_codes, y_pred_codes, average="weighted", zero_division=0)), 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "total_samples": int(len(y_true_codes)),
    }


def load_cache(path: str = CACHE_PATH):
    print(f"[load] {path}")
    df = pl.read_parquet(path)
    X = df.select(FEATURE_NAMES).to_numpy().astype(np.float32)
    y = df["attack_a"].to_numpy().astype(np.int8)
    groups = df["day_id"].to_numpy().astype(np.int32)
    attack_mask = y == 1
    attack_types = df.filter(pl.col("attack_a") == 1)["attack_t"].to_numpy()
    cls_counts = (
        df.group_by("attack_t").agg(pl.len().alias("count")).sort("count", descending=True).to_dicts()
    )
    day_range = {
        "min": int(df["day_id"].min()),
        "max": int(df["day_id"].max()),
        "days": int(df["day_id"].n_unique()),
    }
    print(f"[load] rows={len(y):,} attacks={int(attack_mask.sum()):,} features={X.shape[1]}")
    return X, y, groups, attack_mask, attack_types, cls_counts, day_range


def train_binary(X: np.ndarray, y: np.ndarray):
    print("[binary] stratified split 80/20")
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=800,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=200,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        class_weight="balanced",
        n_jobs=16,
        random_state=42,
        verbosity=-1,
    )
    print("[binary] fitting ...")
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)],
    )
    best_iter = int(model.best_iteration_ or model.n_estimators)
    print(f"[binary] best_iteration={best_iter}")
    val_scores = model.predict_proba(X_va)[:, 1]
    threshold = choose_threshold(y_va, val_scores, 0.001)
    metrics = binary_metrics(y_va, val_scores, threshold)
    print(f"[binary] threshold={threshold:.6f} fpr={metrics['fpr']:.6f} recall={metrics['recall']:.6f} pr_auc={metrics['pr_auc']:.6f}")
    curve = threshold_curve(y_va, val_scores, 100)
    del X_tr, X_va
    return model, best_iter, threshold, metrics, val_scores, y_va, curve


def train_multiclass(X_atk: np.ndarray, attack_types: np.ndarray):
    name_to_code = {name: i for i, name in enumerate(ATTACK_CLASS_NAMES)}
    codes = np.array([name_to_code.get(str(t), -1) for t in attack_types], dtype=np.int16)
    valid_mask = codes >= 0
    X_atk = X_atk[valid_mask]
    codes = codes[valid_mask]
    print(f"[multi] samples={len(codes):,} classes={len(ATTACK_CLASS_NAMES)}")
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_atk, codes, test_size=0.2, random_state=42, stratify=codes
    )
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(ATTACK_CLASS_NAMES),
        n_estimators=600,
        learning_rate=0.06,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        class_weight="balanced",
        n_jobs=16,
        random_state=42,
        verbosity=-1,
    )
    print("[multi] fitting ...")
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)],
    )
    best_iter = int(model.best_iteration_ or model.n_estimators)
    print(f"[multi] best_iteration={best_iter}")
    val_pred = model.predict(X_va)
    metrics = multiclass_metrics(y_va, val_pred, ATTACK_CLASS_NAMES)
    print(f"[multi] accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}")
    del X_tr
    return model, best_iter, metrics, X_atk, codes, X_va, y_va


def train_iso(X: np.ndarray, y: np.ndarray, attack_mask: np.ndarray, val_scores: np.ndarray, threshold: float):
    normal_idx = np.flatnonzero(~attack_mask)
    sample_size = min(1_000_000, len(normal_idx))
    rng = np.random.default_rng(42)
    sampled = rng.choice(normal_idx, size=sample_size, replace=False)
    print(f"[iso] fitting on {sample_size:,} normal rows")
    iso = IsolationForest(
        n_estimators=200,
        max_samples=1.0,
        contamination=0.01,
        n_jobs=16,
        random_state=42,
    )
    iso.fit(X[sampled])
    normal_scores = iso.score_samples(X[sampled])
    iso_threshold = float(np.percentile(normal_scores, 1.0))
    # Evaluate on a modest random validation sample.
    n_val = min(200_000, len(y))
    rng_val = np.random.default_rng(43)
    val_idx = rng_val.choice(len(y), size=n_val, replace=False)
    val_iso_scores = iso.score_samples(X[val_idx])
    iso_pred = (val_iso_scores <= iso_threshold).astype(np.int8)
    iso_y = y[val_idx]
    tn = int(((iso_y == 0) & (iso_pred == 0)).sum())
    fp = int(((iso_y == 0) & (iso_pred == 1)).sum())
    fn = int(((iso_y == 1) & (iso_pred == 0)).sum())
    tp = int(((iso_y == 1) & (iso_pred == 1)).sum())
    iso_stats = {
        "threshold": iso_threshold,
        "fpr": round(fp / max(1, fp + tn), 6),
        "fnr": round(fn / max(1, fn + tp), 6),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "sample_size": int(sample_size),
    }
    print(f"[iso] fpr={iso_stats['fpr']:.4f} fnr={iso_stats['fnr']:.4f}")
    return iso, iso_stats


def export_package(
    binary,
    multi,
    iso,
    threshold,
    metrics_binary,
    metrics_multi,
    curve,
    val_scores,
    val_labels,
    attack_detection_rate,
    attack_validation_names,
    cls_counts,
    day_range,
    binary_best_iter,
    multi_best_iter,
    iso_stats,
):
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "examples"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "reports"), exist_ok=True)

    feature_importance = {}
    try:
        imp = binary.feature_importances_
        total = float(imp.sum()) or 1.0
        feature_importance = {
            name: round(float(v) / total, 6) for name, v in zip(FEATURE_NAMES, imp)
        }
    except Exception:
        pass

    attack_type_counts = {row["attack_t"]: int(row["count"]) for row in cls_counts}

    stats = dict(metrics_binary)
    stats["attack_type_counts"] = attack_type_counts
    stats["attack_detection_rate"] = attack_detection_rate
    stats["training_timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    stats["threshold_used"] = round(float(threshold), 6)

    bundle = {
        "binary_model": binary,
        "multi_model": multi,
        "iso_model": iso,
        # Backward-compatible aliases used by the existing Flask code.
        "rf_model": binary,
        "model": binary,
        "encoders": {},
        "feature_names": FEATURE_NAMES,
        "feature_schema": FEATURE_SCHEMA,
        "leaky_columns_excluded": LEAKY_COLUMNS,
        "class_names": CLASS_NAMES,
        "attack_class_names": ATTACK_CLASS_NAMES,
        "class_info": CLASS_INFO,
        "threshold": round(float(threshold), 6),
        "thresholds": {
            "fpr_0.1": round(float(threshold), 6),
            "fpr_1": round(float(choose_threshold(val_labels, val_scores, 0.01)), 6),
            "fpr_5": round(float(choose_threshold(val_labels, val_scores, 0.05)), 6),
        },
        "stats": stats,
        "stats_binary": metrics_binary,
        "stats_multi": metrics_multi,
        "per_class_metrics": metrics_multi.get("per_class", {}),
        "pr_auc": metrics_binary["pr_auc"],
        "roc_auc": metrics_binary["roc_auc"],
        "threshold_curve": curve,
        "test_scores": np.asarray(val_scores, dtype=np.float32),
        "test_labels": np.asarray(val_labels, dtype=np.int8),
        "test_attack_types": attack_validation_names,
        "attack_type_counts": attack_type_counts,
        "attack_detection_rate": attack_detection_rate,
        "feature_importance": feature_importance,
        "iso_stats": iso_stats,
        "training_meta": {
            "rows": int(sum(attack_type_counts.values())),
            "attacks": int(sum(v for k, v in attack_type_counts.items() if k != "none")),
            "days": day_range,
            "binary_best_iteration": binary_best_iter,
            "multi_best_iteration": multi_best_iter,
            "model_type": "lightgbm_binary+multiclass",
            "feature_count": len(FEATURE_NAMES),
        },
        "model_type": "lightgbm_binary+multiclass",
    }

    print(f"[save] writing {ROOT_BUNDLE}")
    joblib.dump(bundle, ROOT_BUNDLE, compress=3)
    model_path = os.path.join(OUT_DIR, "model.joblib")
    print(f"[save] writing {model_path}")
    joblib.dump(bundle, model_path, compress=3)

    # Native LightGBM text exports (portable and inspectable).
    try:
        binary.booster_.save_model(os.path.join(OUT_DIR, "binary_model.txt"))
        multi.booster_.save_model(os.path.join(OUT_DIR, "multi_model.txt"))
    except Exception as exc:
        print(f"[save] native export skipped: {exc}")
    try:
        joblib.dump(iso, os.path.join(OUT_DIR, "iso_model.joblib"), compress=3)
    except Exception as exc:
        print(f"[save] iso export skipped: {exc}")

    _safe_json(os.path.join(OUT_DIR, "feature_schema.json"), FEATURE_SCHEMA)
    _safe_json(
        os.path.join(OUT_DIR, "class_map.json"),
        {
            "class_names": CLASS_NAMES,
            "attack_class_names": ATTACK_CLASS_NAMES,
            "class_info": CLASS_INFO,
        },
    )
    _safe_json(
        os.path.join(OUT_DIR, "thresholds.json"),
        bundle["thresholds"] | {"default": bundle["threshold"]},
    )
    _safe_json(os.path.join(OUT_DIR, "metrics.json"), {
        "binary": metrics_binary,
        "multiclass": metrics_multi,
        "attack_detection_rate": attack_detection_rate,
        "attack_type_counts": attack_type_counts,
        "iso": iso_stats,
        "training_meta": bundle["training_meta"],
    })
    return bundle


def train_all(cache_path: str = CACHE_PATH):
    started = time.time()
    X, y, groups, attack_mask, attack_types, cls_counts, day_range = load_cache(cache_path)

    binary, binary_best, threshold, metrics_binary, val_scores, val_labels, curve = train_binary(X, y)

    # Attack-only slice for the multiclass model.
    X_atk = X[attack_mask]
    multi, multi_best, metrics_multi, X_atk_used, codes_used, X_va_atk, y_va_codes = train_multiclass(X_atk, attack_types)

    # Per-attack recall for the *binary* detector, measured on the attack-only
    # validation split used by the multiclass model.
    attack_scores = binary.predict_proba(X_va_atk)[:, 1]
    attack_preds = (attack_scores >= threshold).astype(np.int8)
    attack_detection_rate = {}
    for code, name in enumerate(ATTACK_CLASS_NAMES):
        mask = y_va_codes == code
        if mask.any():
            attack_detection_rate[name] = round(float(attack_preds[mask].mean()), 6)
    attack_validation_names = np.array([ATTACK_CLASS_NAMES[int(c)] for c in y_va_codes], dtype=object)

    iso, iso_stats = train_iso(X, y, attack_mask, val_scores, threshold)

    # Retrain final models on 100% of the data using the early-stopped tree count.
    print("[final] retraining binary on all rows ...")
    final_binary = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=max(50, binary_best),
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=200,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        class_weight="balanced",
        n_jobs=16,
        random_state=42,
        verbosity=-1,
    )
    final_binary.fit(X, y)

    print("[final] retraining multiclass on all attack rows ...")
    final_multi = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(ATTACK_CLASS_NAMES),
        n_estimators=max(50, multi_best),
        learning_rate=0.06,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        class_weight="balanced",
        n_jobs=16,
        random_state=42,
        verbosity=-1,
    )
    final_multi.fit(X_atk_used, codes_used)

    bundle = export_package(
        final_binary,
        final_multi,
        iso,
        threshold,
        metrics_binary,
        metrics_multi,
        curve,
        val_scores,
        val_labels,
        attack_detection_rate,
        attack_validation_names,
        cls_counts,
        day_range,
        binary_best,
        multi_best,
        iso_stats,
    )
    elapsed = time.time() - started
    print(f"[done] total {elapsed:.1f}s")
    return bundle


def train_improved(csv_path: str | None = None, output_dir: str | None = None, **kwargs):
    """Compatibility entry point used by the Flask retrain endpoint."""
    cache = CACHE_PATH
    if csv_path and os.path.abspath(csv_path) != os.path.abspath(os.path.join(BASE_DIR, "allFlows.csv")):
        # A custom upload: rebuild the cache from that CSV first.
        import prepare_data

        cache = os.path.join(BASE_DIR, "cache", "uploaded_features.parquet")
        prepare_data.prepare(csv_path, cache)
    else:
        if not os.path.exists(cache):
            import prepare_data

            prepare_data.prepare(os.path.join(BASE_DIR, "allFlows.csv"), cache)
    return train_all(cache)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=CACHE_PATH)
    args = parser.parse_args()
    train_all(args.cache)
