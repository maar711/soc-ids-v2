"""Compatibility wrapper for the old training entry point.

The real training pipeline is implemented in ``train_v2.py``.  This module
exists so older code can still call ``train_improved`` without importing the
legacy (leaky-feature) implementation.
"""
from train_v2 import train_all, train_improved

__all__ = ["train_all", "train_improved"]

if __name__ == "__main__":
    train_all()
