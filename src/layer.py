"""Alias module re-exporting layers, initializers, and loss functions."""
from src.nn.init import initialize_weights
from src.nn.layers import (
    Dropout,
    ELU,
    Layer,
    LeakyReLU,
    Linear,
    MLP,
    ReLU,
    Sequential,
    Sigmoid,
    Softmax,
    Tanh,
    _make_activation as build_activation,
)
from src.nn.losses import (
    BCELoss,
    CrossEntropyLoss,
    MSELoss,
    bce_loss,
    cross_entropy_loss,
    mse_loss,
)

Module = Layer

__all__ = [
    "initialize_weights",
    "Layer",
    "Module",
    "Linear",
    "ReLU",
    "Sigmoid",
    "Softmax",
    "Tanh",
    "LeakyReLU",
    "ELU",
    "Dropout",
    "Sequential",
    "MLP",
    "build_activation",
    "mse_loss",
    "bce_loss",
    "cross_entropy_loss",
    "MSELoss",
    "BCELoss",
    "CrossEntropyLoss",
]
