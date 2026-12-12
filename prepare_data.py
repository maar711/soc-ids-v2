"""Build the training cache from allFlows.csv using Polars streaming."""
from __future__ import annotations

import argparse
import os
import time

import polars as pl

from features import FEATURE_NAMES, build_lazy_features


def prepare(csv_path: str = "allFlows.csv", out_path: str = "cache/features.parquet") -> str:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    started = time.time()
    print(f"[prepare] scanning {csv_path} ...")
    lf = pl.scan_csv(
        csv_path,
        separator=",",
        quote_char='"',
        null_values=[""],
        infer_schema_length=10_000,
    )
    lf = build_lazy_features(lf)
    print(f"[prepare] writing {out_path} ...")
    lf.sink_parquet(out_path, compression="zstd")
    elapsed = time.time() - started

    summary = (
        pl.scan_parquet(out_path)
        .select(
            pl.len().alias("rows"),
            pl.col("attack_a").sum().alias("attacks"),
            pl.col("day_id").n_unique().alias("days"),
        )
        .collect()
        .to_dicts()[0]
    )
    print(f"[prepare] done in {elapsed:.1f}s -> {summary}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="allFlows.csv")
    parser.add_argument("--out", default="cache/features.parquet")
    args = parser.parse_args()
    prepare(args.csv, args.out)
