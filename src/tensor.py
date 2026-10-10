"""Alias module re-exporting Tensor and unbroadcast for flat src/ imports."""
from src.engine.tensor import Tensor, topological_sort, unbroadcast

__all__ = ["Tensor", "unbroadcast", "topological_sort"]
