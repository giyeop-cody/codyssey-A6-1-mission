"""Unit tests for Tensor autograd, broadcasting, weight initializers, layers, losses, and optimizers."""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DEFAULT_EPS, DEFAULT_SEED, GRADCHECK_TOL
from src.engine.gradcheck import gradcheck_tensor, layer_gradcheck_suite
from src.engine.tensor import Tensor, unbroadcast
from src.nn.init import initialize_weights
from src.nn.layers import (
    Dropout,
    ELU,
    LeakyReLU,
    Linear,
    MLP,
    ReLU,
    Sequential,
    Sigmoid,
    Softmax,
    Tanh,
)
from src.nn.losses import bce_loss, cross_entropy_loss, mse_loss
from src.nn.optims import Adam, SGD


def test_tensor_dag_multi_use_accumulation():
    """Variable used along multiple paths accumulates gradients instead of overwriting."""
    x = Tensor([2.0, -3.0], requires_grad=True)
    y = (x * x) + (3.0 * x)
    loss = y.sum()
    loss.backward()
    # d/dx (x^2 + 3x) = 2x + 3 -> [7.0, -3.0]
    np.testing.assert_allclose(x.grad, np.array([7.0, -3.0]), rtol=1e-12, atol=1e-12)


def test_broadcasting_bias_and_rank_mismatch():
    """Verify (32, 4) + (4,) and (4, 1) + (1, 5) unbroadcasting without shape errors."""
    rng = np.random.default_rng(DEFAULT_SEED)
    a = Tensor(rng.normal(size=(32, 8)))
    W = Tensor(rng.normal(size=(8, 4)))
    b = Tensor(np.ones(4))
    z = a.matmul(W) + b
    loss = z.sum()
    loss.backward()
    assert b.grad.shape == (4,)
    np.testing.assert_allclose(b.grad, np.full(4, 32.0), rtol=1e-12, atol=1e-12)

    u = Tensor(rng.normal(size=(4, 1)))
    v = Tensor(rng.normal(size=(1, 5)))
    s = (u + v).sum()
    s.backward()
    assert u.grad.shape == (4, 1)
    assert v.grad.shape == (1, 5)
    np.testing.assert_allclose(u.grad, np.full((4, 1), 5.0))
    np.testing.assert_allclose(v.grad, np.full((1, 5), 4.0))


def test_weight_initializers_variance_and_zero():
    """Verify Zero, Random N(0,1), He N(0,sqrt(2/n_in)), and Xavier N(0,sqrt(2/(n_in+n_out)))."""
    rng = np.random.default_rng(DEFAULT_SEED)
    n_in, n_out = 200, 100
    w_zero = initialize_weights(n_in, n_out, "zero", rng=rng)
    assert np.all(w_zero == 0.0)

    w_rand = initialize_weights(n_in, n_out, "random", rng=rng)
    assert 0.9 < np.std(w_rand) < 1.1

    w_he = initialize_weights(n_in, n_out, "he", rng=rng)
    expected_he = np.sqrt(2.0 / n_in)
    assert 0.9 * expected_he < np.std(w_he) < 1.1 * expected_he

    w_xav = initialize_weights(n_in, n_out, "xavier", rng=rng)
    expected_xav = np.sqrt(2.0 / (n_in + n_out))
    assert 0.9 * expected_xav < np.std(w_xav) < 1.1 * expected_xav


def test_inverted_dropout_train_vs_eval_expectation():
    """Verify Inverted Dropout scales active units by 1/(1-p) in train mode and is identity in eval mode."""
    x = Tensor(np.ones((2000, 50), dtype=np.float64))
    drop = Dropout(p=0.4, rng=np.random.default_rng(DEFAULT_SEED))
    drop.train(True)
    out_tr = drop(x)
    out_tr.sum().backward()
    # Expected mean in train mode is 1.0, active value is 1/(1-0.4) = 1.6667
    assert 0.97 < float(np.mean(out_tr.data)) < 1.03
    assert np.allclose(np.unique(out_tr.data), [0.0, 1.0 / 0.6])

    drop.eval()
    out_ev = drop(x)
    np.testing.assert_allclose(out_ev.data, x.data)


def test_all_modules_pass_gradcheck():
    """Every operator, layer, bonus activation, and loss passes gradcheck <= 1e-7."""
    suite = layer_gradcheck_suite(eps=DEFAULT_EPS, tol=GRADCHECK_TOL)
    assert len(suite) == 15
    assert "Division" in suite  # 원문 4-1: + - * / matmul 모두
    for name, res in suite.items():
        assert res["passed"] is True, f"{name} failed gradcheck with {res['max_rel_error']}"


def test_flat_module_aliases():
    """Verify spec 2-1 flat aliases src/{tensor,autograd,layer,optimizer}.py."""
    from src.autograd import gradcheck_tensor as gc_alias, numerical_gradient as ng_alias
    from src.layer import Dropout as DropAlias, Linear as LinAlias, ReLU as ReluAlias
    from src.optimizer import Adam as AdamAlias, SGD as SgdAlias
    from src.tensor import Tensor as TensorAlias

    assert TensorAlias is Tensor
    assert gc_alias is gradcheck_tensor
    assert callable(ng_alias)
    assert LinAlias is Linear and ReluAlias is ReLU and DropAlias is Dropout
    assert SgdAlias is SGD and AdamAlias is Adam



def test_cross_entropy_exact_for_huge_logits():
    """2026-10-11 정정(F6): CE 는 clip 없이 log-softmax 로 정확히 계산한다.

    logit [1000, 0, -1000], 정답 클래스 2 → 정확한 손실 = 2000. 예전 clip(p, 1e-12) 구현은 27.63 으로 잘렸다.
    """
    from src.nn.layers import Softmax
    from src.nn.losses import cross_entropy_loss

    target = np.array([[0.0, 0.0, 1.0]])
    z1 = Tensor(np.array([[1000.0, 0.0, -1000.0]]), requires_grad=True)
    loss_logits = cross_entropy_loss(z1, target, from_logits=True)
    assert abs(float(loss_logits.data) - 2000.0) < 1e-9
    z2 = Tensor(np.array([[1000.0, 0.0, -1000.0]]), requires_grad=True)
    loss_fused = cross_entropy_loss(Softmax()(z2), target)
    assert abs(float(loss_fused.data) - 2000.0) < 1e-9
    loss_fused.backward()
    np.testing.assert_allclose(z2.grad, [[1.0, 0.0, -1.0]], atol=1e-12)


def test_backward_twice_documented_behavior():
    """README §7 에 적은 한계를 고정한다: 중간 노드 grad 를 초기화하지 않으므로 두 번째 backward 는 36 -> 144."""
    a = Tensor(np.array([2.0]), requires_grad=True)
    b = a * 3.0
    loss = (b * b).sum()
    loss.backward()
    np.testing.assert_allclose(a.grad, [36.0])
    loss.backward()
    np.testing.assert_allclose(a.grad, [144.0])
