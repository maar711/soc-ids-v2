"""Shared feature engineering and prediction helpers for the SOC IDS model.

This module is intentionally dependency-light: it uses only numpy/pandas at
inference time, while ``build_lazy_features`` provides the equivalent Polars
pipeline for fast training-data preparation.

The raw ``allFlows.csv`` contains 19 label-derived columns (positions 64-82)
that are NOT features.  They are deliberately excluded here.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


RAW_COLUMNS = [
    "ts_year", "ts_month", "ts_day",
    "td", "sa", "da", "sp", "dp", "pr",
    "_flag1", "_flag2", "_flag3", "_flag4", "_flag5", "_flag6",
    "stos", "ipkt", "ibyt", "sas", "das",
    "attack_t", "attack_a",
]

# These are the columns that must never be used as model inputs.
LEAKY_COLUMNS = [
    "icmp_dst_ip_b", "icmp_src_ip", "udp_dst_p",
    "tcp_f_s", "tcp_f_n_a", "tcp_f_n_f", "tcp_f_n_r",
    "tcp_f_n_p", "tcp_f_n_u", "tcp_dst_p", "tcp_src_dst_f_s",
    "tcp_src_tftp", "tcp_src_kerb", "tcp_src_rpc", "tcp_dst_p_src",
    "smtp_dst", "udp_p_r_range", "p_range_dst", "udp_src_p_0",
]

FEATURE_NAMES = [
    "td", "sp", "dp", "stos", "ipkt", "ibyt",
    "same_ip", "same_port",
    "log_td", "log_ipkt", "log_ibyt",
    "bytes_per_pkt", "pkts_per_sec", "bytes_per_sec",
    "syn", "ack", "psh", "rst", "fin",
    "proto_code", "src_port_cat", "dst_port_cat",
]

FEATURE_SCHEMA: dict[str, dict[str, Any]] = {
    "td": {"type": "numeric", "default": 0.0, "description": "Flow duration (seconds)"},
    "sp": {"type": "numeric", "default": 0, "description": "Source port"},
    "dp": {"type": "numeric", "default": 0, "description": "Destination port"},
    "stos": {"type": "numeric", "default": 0, "description": "Source type of service"},
    "ipkt": {"type": "numeric", "default": 0.0, "description": "Input packet count"},
    "ibyt": {"type": "numeric", "default": 0.0, "description": "Input byte count"},
    "same_ip": {"type": "numeric", "default": 0, "description": "Source IP equals destination IP"},
    "same_port": {"type": "numeric", "default": 0, "description": "Source port equals destination port"},
    "log_td": {"type": "numeric", "default": 0.0, "description": "log1p(flow duration)"},
    "log_ipkt": {"type": "numeric", "default": 0.0, "description": "log1p(packet count)"},
    "log_ibyt": {"type": "numeric", "default": 0.0, "description": "log1p(byte count)"},
    "bytes_per_pkt": {"type": "numeric", "default": 0.0, "description": "Bytes per packet"},
    "pkts_per_sec": {"type": "numeric", "default": 0.0, "description": "Packets per second"},
    "bytes_per_sec": {"type": "numeric", "default": 0.0, "description": "Bytes per second"},
    "syn": {"type": "numeric", "default": 0, "description": "TCP SYN flag"},
    "ack": {"type": "numeric", "default": 0, "description": "TCP ACK flag"},
    "psh": {"type": "numeric", "default": 0, "description": "TCP PSH flag"},
    "rst": {"type": "numeric", "default": 0, "description": "TCP RST flag"},
    "fin": {"type": "numeric", "default": 0, "description": "TCP FIN flag"},
    "proto_code": {"type": "numeric", "default": 0, "description": "Encoded protocol"},
    "src_port_cat": {"type": "numeric", "default": 0, "description": "Source port category code"},
    "dst_port_cat": {"type": "numeric", "default": 0, "description": "Destination port category code"},
}

PROTOCOL_MAP = {
    "UNKNOWN": 0,
    "ICMP": 1,
    "TCP": 2,
    "UDP": 3,
    "IPV6": 4,
    "ESP": 5,
    "GRE": 6,
    "ICMP6": 7,
    "AH": 8,
    "IGMP": 9,
    "OSPF": 10,
}

PORT_CATEGORY_MAP = {
    "unknown": 0,
    "zero": 1,
    "dns": 2,
    "http": 3,
    "https": 4,
    "smb": 5,
    "smtp": 6,
    "blaster": 7,
    "rpc": 8,
    "kerberos": 9,
    "tftp": 10,
    "rdp": 11,
    "ssh": 12,
    "mysql": 13,
    "ntp": 14,
    "snmp": 15,
    "ldap": 16,
    "well_known_other": 17,
    "registered": 18,
    "ephemeral": 19,
}

# Multiclass model is trained on attack rows only.  These names are ordered by
# the encoded label used during training.
ATTACK_CLASS_NAMES = [
    "tcp_syn_f",
    "tcp_red_w",
    "icmp_smf",
    "udp_f",
    "tcp_land",
    "tcp_w32_w",
    "icmp_f",
    "http_f",
    "tcp_udp_win_p",
    "udp_reaper_w",
    "smtp_b",
    "udp_0",
]
CLASS_NAMES = ["none"] + ATTACK_CLASS_NAMES

CLASS_INFO: dict[str, dict[str, str]] = {
    "none": {
        "ar": "طبيعي",
        "severity": "low",
        "action": "لا إجراء مطلوب",
    },
    "tcp_syn_f": {
        "ar": "هجوم SYN Flood",
        "severity": "critical",
        "action": "تفعيل SYN Cookies وتحديد معدل الاتصالات",
    },
    "tcp_red_w": {
        "ar": "دودة Red/CodeRed",
        "severity": "critical",
        "action": "عزل المضيف المصاب وفحص خدمات الويب",
    },
    "icmp_smf": {
        "ar": "هجوم ICMP Smurf",
        "severity": "high",
        "action": "حجب ICMP Broadcast وتصفية المصادر المزيفة",
    },
    "udp_f": {
        "ar": "هجوم UDP Flood",
        "severity": "high",
        "action": "تحديد معدل UDP وحجب المصادر المتكررة",
    },
    "tcp_land": {
        "ar": "هجوم LAND",
        "severity": "high",
        "action": "حجب الحزم ذات عناوين/منافذ مصدر ووجهة متطابقة",
    },
    "tcp_w32_w": {
        "ar": "دودة W32/Blaster",
        "severity": "critical",
        "action": "عزل المنفذ 4444 وفحص المضيفين المصابين",
    },
    "icmp_f": {
        "ar": "هجوم ICMP Flood",
        "severity": "high",
        "action": "تحديد معدل ICMP وحجب المصادر المتكررة",
    },
    "http_f": {
        "ar": "هجوم HTTP Flood",
        "severity": "high",
        "action": "تفعيل WAF وتحديد معدل الطلبات",
    },
    "tcp_udp_win_p": {
        "ar": "استغلال SMB/دودة",
        "severity": "critical",
        "action": "عزل المنفذ 445 وتطبيق تحديثات SMB",
    },
    "udp_reaper_w": {
        "ar": "دودة Reaper IoT",
        "severity": "critical",
        "action": "عزل أجهزة IoT المصابة وفحص حركة المنافذ",
    },
    "smtp_b": {
        "ar": "تخمين كلمات مرور SMTP",
        "severity": "high",
        "action": "تحديد معدل SMTP وتفعيل الحظر المؤقت",
    },
    "udp_0": {
        "ar": "شذوذ UDP Port 0",
        "severity": "medium",
        "action": "فحص الحزم ذات المنفذ 0 وحجبها",
    },
}


def _protocol_code(value: Any) -> int:
    return PROTOCOL_MAP.get(str(value).strip().upper(), 0)


def _port_code(value: Any) -> int:
    try:
        port = int(float(value))
    except (TypeError, ValueError):
        return PORT_CATEGORY_MAP["unknown"]
    if port <= 0:
        return PORT_CATEGORY_MAP["zero"]
    if port == 53:
        return PORT_CATEGORY_MAP["dns"]
    if port in (80, 8080, 8000):
        return PORT_CATEGORY_MAP["http"]
    if port in (443, 8443):
        return PORT_CATEGORY_MAP["https"]
    if port == 445:
        return PORT_CATEGORY_MAP["smb"]
    if port in (25, 465, 587):
        return PORT_CATEGORY_MAP["smtp"]
    if port == 4444:
        return PORT_CATEGORY_MAP["blaster"]
    if port == 135:
        return PORT_CATEGORY_MAP["rpc"]
    if port == 88:
        return PORT_CATEGORY_MAP["kerberos"]
    if port == 69:
        return PORT_CATEGORY_MAP["tftp"]
    if port == 3389:
        return PORT_CATEGORY_MAP["rdp"]
    if port == 22:
        return PORT_CATEGORY_MAP["ssh"]
    if port == 3306:
        return PORT_CATEGORY_MAP["mysql"]
    if port == 123:
        return PORT_CATEGORY_MAP["ntp"]
    if port == 161:
        return PORT_CATEGORY_MAP["snmp"]
    if port == 389:
        return PORT_CATEGORY_MAP["ldap"]
    if port < 1024:
        return PORT_CATEGORY_MAP["well_known_other"]
    if port < 49152:
        return PORT_CATEGORY_MAP["registered"]
    return PORT_CATEGORY_MAP["ephemeral"]


def _port_category_expr(col: str):
    """Polars expression equivalent of :func:`_port_code`."""
    import polars as pl

    c = pl.col(col).cast(pl.Int32, strict=False).fill_null(0)
    return (
        pl.when(c <= 0).then(PORT_CATEGORY_MAP["zero"])
        .when(c == 53).then(PORT_CATEGORY_MAP["dns"])
        .when(c.is_in([80, 8080, 8000])).then(PORT_CATEGORY_MAP["http"])
        .when(c.is_in([443, 8443])).then(PORT_CATEGORY_MAP["https"])
        .when(c == 445).then(PORT_CATEGORY_MAP["smb"])
        .when(c.is_in([25, 465, 587])).then(PORT_CATEGORY_MAP["smtp"])
        .when(c == 4444).then(PORT_CATEGORY_MAP["blaster"])
        .when(c == 135).then(PORT_CATEGORY_MAP["rpc"])
        .when(c == 88).then(PORT_CATEGORY_MAP["kerberos"])
        .when(c == 69).then(PORT_CATEGORY_MAP["tftp"])
        .when(c == 3389).then(PORT_CATEGORY_MAP["rdp"])
        .when(c == 22).then(PORT_CATEGORY_MAP["ssh"])
        .when(c == 3306).then(PORT_CATEGORY_MAP["mysql"])
        .when(c == 123).then(PORT_CATEGORY_MAP["ntp"])
        .when(c == 161).then(PORT_CATEGORY_MAP["snmp"])
        .when(c == 389).then(PORT_CATEGORY_MAP["ldap"])
        .when(c < 1024).then(PORT_CATEGORY_MAP["well_known_other"])
        .when(c < 49152).then(PORT_CATEGORY_MAP["registered"])
        .otherwise(PORT_CATEGORY_MAP["ephemeral"])
        .cast(pl.Int8)
    )


def _protocol_expr():
    import polars as pl

    c = pl.col("pr").cast(pl.Utf8).fill_null("UNKNOWN").str.to_uppercase()
    expr = pl.when(c == "TCP").then(PROTOCOL_MAP["TCP"])
    for name, code in PROTOCOL_MAP.items():
        if name == "TCP":
            continue
        expr = expr.when(c == name).then(code)
    return expr.otherwise(PROTOCOL_MAP["UNKNOWN"]).cast(pl.Int8)


def build_lazy_features(lf):
    """Build the final numeric feature frame from a Polars LazyFrame.

    ``lf`` must contain the columns in :data:`RAW_COLUMNS`.
    """
    import polars as pl

    lf = lf.select(RAW_COLUMNS)
    lf = lf.with_columns(
        [
            pl.col("td").cast(pl.Float32, strict=False).fill_null(0.0).clip(lower_bound=0.0).alias("td"),
            pl.col("sp").cast(pl.Int32, strict=False).fill_null(0).alias("sp"),
            pl.col("dp").cast(pl.Int32, strict=False).fill_null(0).alias("dp"),
            pl.col("stos").cast(pl.Float32, strict=False).fill_null(0.0).alias("stos"),
            pl.col("ipkt").cast(pl.Float32, strict=False).fill_null(0.0).clip(lower_bound=0.0).alias("ipkt"),
            pl.col("ibyt").cast(pl.Float32, strict=False).fill_null(0.0).clip(lower_bound=0.0).alias("ibyt"),
            pl.col("sas").cast(pl.Float32, strict=False).fill_null(0.0).alias("sas"),
            pl.col("das").cast(pl.Float32, strict=False).fill_null(0.0).alias("das"),
            pl.col("pr").cast(pl.Utf8).fill_null("UNKNOWN").alias("pr"),
            pl.col("_flag1").cast(pl.Utf8).fill_null(".").alias("_flag1"),
            pl.col("_flag2").cast(pl.Utf8).fill_null(".").alias("_flag2"),
            pl.col("_flag3").cast(pl.Utf8).fill_null(".").alias("_flag3"),
            pl.col("_flag4").cast(pl.Utf8).fill_null(".").alias("_flag4"),
            pl.col("_flag5").cast(pl.Utf8).fill_null(".").alias("_flag5"),
            pl.col("_flag6").cast(pl.Utf8).fill_null(".").alias("_flag6"),
            pl.col("sa").cast(pl.Utf8).fill_null("").alias("sa"),
            pl.col("da").cast(pl.Utf8).fill_null("").alias("da"),
            pl.col("attack_t").cast(pl.Utf8).fill_null("none").alias("attack_t"),
            pl.col("attack_a").cast(pl.Int8, strict=False).fill_null(0).alias("attack_a"),
            (pl.col("ts_year").cast(pl.Int32, strict=False).fill_null(0) * 10000
             + pl.col("ts_month").cast(pl.Int32, strict=False).fill_null(0) * 100
             + pl.col("ts_day").cast(pl.Int32, strict=False).fill_null(0)).alias("day_id"),
        ]
    )
    lf = lf.with_columns(
        [
            (pl.col("sa") == pl.col("da")).cast(pl.Int8).alias("same_ip"),
            (pl.col("sp") == pl.col("dp")).cast(pl.Int8).alias("same_port"),
            pl.col("td").log1p().alias("log_td"),
            pl.col("ipkt").log1p().alias("log_ipkt"),
            pl.col("ibyt").log1p().alias("log_ibyt"),
            (pl.col("ibyt") / pl.max_horizontal(pl.col("ipkt"), pl.lit(1.0))).alias("bytes_per_pkt"),
            (pl.col("ipkt") / pl.max_horizontal(pl.col("td"), pl.lit(0.001))).alias("pkts_per_sec"),
            (pl.col("ibyt") / pl.max_horizontal(pl.col("td"), pl.lit(0.001))).alias("bytes_per_sec"),
            (pl.col("_flag5") == "S").cast(pl.Int8).alias("syn"),
            (pl.col("_flag2") == "A").cast(pl.Int8).alias("ack"),
            (pl.col("_flag3") == "P").cast(pl.Int8).alias("psh"),
            (pl.col("_flag4") == "R").cast(pl.Int8).alias("rst"),
            (pl.col("_flag6") == "F").cast(pl.Int8).alias("fin"),
            _protocol_expr().alias("proto_code"),
            _port_category_expr("sp").alias("src_port_cat"),
            _port_category_expr("dp").alias("dst_port_cat"),
        ]
    )
    return lf.select(["day_id", "attack_t", "attack_a"] + FEATURE_NAMES)


def build_pandas_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pandas equivalent of :func:`build_lazy_features` (inference path)."""
    out = pd.DataFrame(index=df.index)

    def num(name: str, default: float = 0.0) -> pd.Series:
        if name not in df.columns:
            return pd.Series(default, index=df.index, dtype="float64")
        return pd.to_numeric(df[name], errors="coerce").fillna(default).astype("float64")

    td = num("td").clip(lower=0)
    sp = num("sp").astype("int64")
    dp = num("dp").astype("int64")
    stos = num("stos")
    ipkt = num("ipkt").clip(lower=0)
    ibyt = num("ibyt").clip(lower=0)

    def text(name: str, default: str = ".") -> pd.Series:
        if name not in df.columns:
            return pd.Series(default, index=df.index, dtype="object")
        return df[name].fillna(default).astype(str)

    sa = text("sa", "")
    da = text("da", "")

    out["td"] = td
    out["sp"] = sp
    out["dp"] = dp
    out["stos"] = stos
    out["ipkt"] = ipkt
    out["ibyt"] = ibyt
    out["same_ip"] = (sa == da).astype("int8")
    out["same_port"] = (sp == dp).astype("int8")
    out["log_td"] = np.log1p(td)
    out["log_ipkt"] = np.log1p(ipkt)
    out["log_ibyt"] = np.log1p(ibyt)
    out["bytes_per_pkt"] = ibyt / np.maximum(ipkt, 1.0)
    out["pkts_per_sec"] = ipkt / np.maximum(td, 0.001)
    out["bytes_per_sec"] = ibyt / np.maximum(td, 0.001)
    out["syn"] = (text("_flag5") == "S").astype("int8")
    out["ack"] = (text("_flag2") == "A").astype("int8")
    out["psh"] = (text("_flag3") == "P").astype("int8")
    out["rst"] = (text("_flag4") == "R").astype("int8")
    out["fin"] = (text("_flag6") == "F").astype("int8")
    out["proto_code"] = text("pr", "UNKNOWN").map(lambda x: _protocol_code(x)).astype("int8")
    out["src_port_cat"] = sp.map(_port_code).astype("int8")
    out["dst_port_cat"] = dp.map(_port_code).astype("int8")

    # Guard against infinities in rate features.
    for col in ("bytes_per_pkt", "pkts_per_sec", "bytes_per_sec"):
        out[col] = out[col].replace([np.inf, -np.inf], 0.0).clip(lower=0, upper=1e15)

    return out[FEATURE_NAMES].astype("float32")


def build_feature_matrix(rows: Iterable[Mapping[str, Any]]) -> np.ndarray:
    """Build a float32 matrix from an iterable of raw feature dictionaries."""
    rows = list(rows)
    if not rows:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    return build_pandas_features(pd.DataFrame(rows)).to_numpy(dtype=np.float32)


# Fields a human/API user supplies for a single flow.  The model itself uses
# the derived FEATURE_NAMES produced by build_pandas_features().
RAW_INPUT_NAMES = [
    "td", "sa", "da", "sp", "dp", "pr",
    "_flag1", "_flag2", "_flag3", "_flag4", "_flag5", "_flag6",
    "stos", "ipkt", "ibyt",
]

RAW_INPUT_SCHEMA: dict[str, dict[str, Any]] = {
    "td": {"type": "numeric", "default": 0.0, "description": "Flow duration (seconds)"},
    "sa": {"type": "text", "default": "0.0.0.0", "description": "Source IP"},
    "da": {"type": "text", "default": "0.0.0.0", "description": "Destination IP"},
    "sp": {"type": "numeric", "default": 0, "description": "Source port"},
    "dp": {"type": "numeric", "default": 0, "description": "Destination port"},
    "pr": {"type": "categorical", "default": "TCP", "options": list(PROTOCOL_MAP.keys())},
    "_flag1": {"type": "categorical", "default": ".", "options": [".", "U", "unknown"]},
    "_flag2": {"type": "categorical", "default": ".", "options": [".", "A", "unknown"]},
    "_flag3": {"type": "categorical", "default": ".", "options": [".", "P", "unknown"]},
    "_flag4": {"type": "categorical", "default": ".", "options": [".", "R", "x", "unknown"]},
    "_flag5": {"type": "categorical", "default": ".", "options": [".", "S", "c", "unknown"]},
    "_flag6": {"type": "categorical", "default": ".", "options": [".", "F", "2", "a", "unknown"]},
    "stos": {"type": "numeric", "default": 0, "description": "Source type of service"},
    "ipkt": {"type": "numeric", "default": 0, "description": "Input packet count"},
    "ibyt": {"type": "numeric", "default": 0, "description": "Input byte count"},
}


def raw_feature_importance(feature_importance: Mapping[str, float]) -> dict[str, float]:
    """Aggregate model-feature importance onto the raw fields users can supply."""
    mapping = {
        "td": ["td", "log_td"],
        "sp": ["sp", "src_port_cat", "same_port"],
        "dp": ["dp", "dst_port_cat", "same_port"],
        "pr": ["proto_code"],
        "_flag1": [],
        "_flag2": ["ack"],
        "_flag3": ["psh"],
        "_flag4": ["rst"],
        "_flag5": ["syn"],
        "_flag6": ["fin"],
        "stos": ["stos"],
        "ipkt": ["ipkt", "log_ipkt", "pkts_per_sec"],
        "ibyt": ["ibyt", "log_ibyt", "bytes_per_pkt", "bytes_per_sec"],
        "sa": ["same_ip"],
        "da": ["same_ip"],
    }
    out = {name: 0.0 for name in RAW_INPUT_NAMES}
    for raw, sources in mapping.items():
        out[raw] = round(sum(float(feature_importance.get(s, 0.0)) for s in sources), 6)
    return out


def _model_proba(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    scores = model.score_samples(X)
    # IsolationForest-like score: lower is more anomalous.
    return np.clip(1.0 - (scores + 1.0) / 2.0, 0.0, 1.0)


def predict_bundle(
    bundle: Mapping[str, Any],
    rows: Iterable[Mapping[str, Any]],
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Return clear per-row predictions for the Flask app and CLI."""
    rows = list(rows)
    if not rows:
        return []
    if threshold is None:
        threshold = float(bundle.get("threshold", 0.5))

    X = build_feature_matrix(rows)
    binary = bundle.get("binary_model") or bundle.get("rf_model") or bundle.get("model")
    if binary is None:
        raise RuntimeError("Model bundle does not contain a binary model")
    scores = np.asarray(_model_proba(binary, X)[:, 1], dtype=np.float64)
    is_attack = scores >= float(threshold)

    multi = bundle.get("multi_model")
    attack_names = list(bundle.get("attack_class_names") or ATTACK_CLASS_NAMES)
    if multi is not None and np.any(is_attack):
        multi_probs = _model_proba(multi, X[is_attack])
        multi_codes = np.argmax(multi_probs, axis=1)
        multi_conf = np.max(multi_probs, axis=1)
    else:
        multi_codes = None
        multi_conf = None

    results: list[dict[str, Any]] = []
    attack_idx = 0
    for i, score in enumerate(scores):
        if is_attack[i]:
            if multi_codes is not None:
                code = int(multi_codes[attack_idx])
                attack_name = attack_names[code] if 0 <= code < len(attack_names) else "attack"
                confidence = float(multi_conf[attack_idx])
                attack_idx += 1
            else:
                attack_name = "attack"
                confidence = float(score)
            info = CLASS_INFO.get(attack_name, CLASS_INFO["none"])
            results.append(
                {
                    "is_attack": True,
                    "attack_score": round(float(score), 6),
                    "attack_type": attack_name,
                    "attack_type_ar": info["ar"],
                    "severity": info["severity"],
                    "confidence": round(confidence, 6),
                    "recommended_action": info["action"],
                }
            )
        else:
            results.append(
                {
                    "is_attack": False,
                    "attack_score": round(float(score), 6),
                    "attack_type": "none",
                    "attack_type_ar": CLASS_INFO["none"]["ar"],
                    "severity": "low",
                    "confidence": round(float(1.0 - score), 6),
                    "recommended_action": CLASS_INFO["none"]["action"],
                }
            )
    return results
