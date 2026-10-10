"""Alias module re-exporting autograd graph traversal & numerical gradient check."""
from src.engine.tensor import Tensor, topological_sort, unbroadcast
from src.engine.gradcheck import (
    dtype_precision_comparison,
    eps_sweep_experiment,
    gradcheck_tensor,
    layer_gradcheck_suite,
    mutation_detection_suite,
    numerical_gradient,
    relative_error,
)

__all__ = [
    "Tensor",
    "unbroadcast",
    "topological_sort",
    "numerical_gradient",
    "relative_error",
    "gradcheck_tensor",
    "layer_gradcheck_suite",
    "eps_sweep_experiment",
    "dtype_precision_comparison",
    "mutation_detection_suite",
]
