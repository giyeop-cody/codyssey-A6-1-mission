"""Original MNIST (28x28, 60k/10k) 1-epoch classification with the custom Tensor engine (optional track).

왜 이 파일이 있나 (2026-10-11 감사 F9):
  - 과제 원문 최종 결과물 5 는 "XOR 문제 해결 및 MNIST 분류 수행 코드" 이고, 자가 체크리스트는
    "MNIST 분류 시 1 Epoch 에서 정확도 80% 이상인가?" 를 묻는다.
  - 성공 기준 표는 MNIST 를 '(선택) · 소형 실험 기준' 으로 두고 부록이 load_digits() 를 'MNIST 소형판' 으로
    권장하므로 G4 는 examples/digits.py(load_digits) 로 판정한다. 이 파일은 그 해석이 틀렸을 경우까지
    덮기 위해 **원본 MNIST** 로도 같은 기준을 잰다(스터디로그 03 결정 6 의 약속 이행).

데이터 처리 (원문 부록: "데이터를 NumPy 배열로 변환하여 사용하는 과정을 반드시 거치도록"):
  1. IDX gzip 4개를 data/mnist/ 에 내려받고 MD5 로 무결성 확인 (data/ 는 .gitignore — 커밋하지 않는다)
  2. IDX 헤더(magic, 차원)를 직접 파싱해 np.frombuffer 로 uint8 배열 → float64 [0, 1] 정규화 → (N, 784) 평탄화
  3. 라벨은 정수 배열 → one-hot (N, 10)

네트워크가 없으면 내려받기를 건너뛰고 종료 코드 0 으로 끝낸다(커밋된 reports/mnist_metrics.json 은 건드리지 않는다).
"""
from __future__ import annotations

import gzip
import hashlib
import pathlib
import struct
import sys
import time
import urllib.request
from typing import Dict, List

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    DEFAULT_SEED,
    MNIST_ACC_TARGET,
    MNIST_BATCH_SIZE,
    MNIST_EARLY_ITERS,
    MNIST_HIDDEN,
    MNIST_LR,
    REPORTS_DIR,
)
from src._common import dump_json, ensure_dirs
from src.engine.tensor import Tensor
from src.nn.init import initialize_weights
from src.nn.layers import Linear, ReLU, Softmax
from src.nn.losses import cross_entropy_loss
from src.nn.optims import SGD

DATA_DIR = ROOT / "data" / "mnist"
MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
# 널리 쓰이는 원본 파일 MD5 (torchvision.datasets.MNIST 와 동일 값)
FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
    "train_labels": ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
    "test_images": ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
}


def _md5(path: pathlib.Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def download_mnist() -> bool:
    """Download (or reuse cached) MNIST IDX files. Returns False if unavailable."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for fname, md5 in FILES.values():
        target = DATA_DIR / fname
        if target.exists() and _md5(target) == md5:
            continue
        ok = False
        for base in MIRRORS:
            try:
                with urllib.request.urlopen(base + fname, timeout=60) as resp:
                    target.write_bytes(resp.read())
                if _md5(target) == md5:
                    ok = True
                    break
            except Exception as exc:  # network errors → try next mirror
                print(f"  [mnist] mirror failed: {base}{fname} ({exc.__class__.__name__})")
        if not ok:
            return False
    return True


def _read_idx(path: pathlib.Path) -> np.ndarray:
    """Parse an IDX (gzip) file into a NumPy uint8 array using its own header."""
    raw = gzip.decompress(path.read_bytes())
    zero, dtype_code, ndim = struct.unpack(">HBB", raw[:4])
    if zero != 0 or dtype_code != 0x08:
        raise ValueError(f"unexpected IDX header in {path.name}: {raw[:4]!r}")
    dims = struct.unpack(">" + "I" * ndim, raw[4 : 4 + 4 * ndim])
    data = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    return data.reshape(dims)


def load_mnist_numpy() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_tr = _read_idx(DATA_DIR / FILES["train_images"][0]).reshape(-1, 28 * 28).astype(np.float64) / 255.0
    y_tr = _read_idx(DATA_DIR / FILES["train_labels"][0]).astype(np.int64)
    x_te = _read_idx(DATA_DIR / FILES["test_images"][0]).reshape(-1, 28 * 28).astype(np.float64) / 255.0
    y_te = _read_idx(DATA_DIR / FILES["test_labels"][0]).astype(np.int64)
    return x_tr, np.eye(10)[y_tr], x_te, np.eye(10)[y_te]


def train_mnist_one_epoch(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    init_method: str,
    lr: float = MNIST_LR,
    hidden: int = MNIST_HIDDEN,
    batch_size: int = MNIST_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
) -> Dict[str, object]:
    """784 -> hidden (ReLU) -> 10 (Softmax + CE), SGD, exactly 1 epoch over the 60k training set."""
    rng = np.random.default_rng(seed)
    fc1 = Linear(784, hidden, init="zero")
    fc1.W = Tensor(initialize_weights(784, hidden, method=init_method, rng=rng), requires_grad=True)
    fc2 = Linear(hidden, 10, init="zero")
    fc2.W = Tensor(initialize_weights(hidden, 10, method=init_method, rng=rng), requires_grad=True)
    act, softmax = ReLU(), Softmax(axis=-1)
    opt = SGD([fc1.W, fc1.b, fc2.W, fc2.b], lr=lr)
    perm = rng.permutation(len(x_tr))

    iter_losses: List[float] = []
    t0 = time.perf_counter()
    for start in range(0, len(x_tr), batch_size):
        idx = perm[start : start + batch_size]
        opt.zero_grad()
        probs = softmax(fc2(act(fc1(Tensor(x_tr[idx], requires_grad=False)))))
        loss = cross_entropy_loss(probs, y_tr[idx], from_logits=False)
        loss.backward()
        opt.step()
        iter_losses.append(float(loss.data))
    train_sec = time.perf_counter() - t0
    print(f"  [MNIST 1ep] init={init_method} trained in {train_sec:.1f}s (wall time, not saved to JSON for byte reproducibility)")

    logits_te = fc2(act(fc1(Tensor(x_te, requires_grad=False))))
    test_acc = float(np.mean(np.argmax(logits_te.data, axis=1) == np.argmax(y_te, axis=1)))
    test_loss = float(cross_entropy_loss(softmax(logits_te), y_te, from_logits=False).data)
    return {
        "init": init_method,
        "lr": lr,
        "hidden": hidden,
        "batch_size": batch_size,
        "epochs": 1,
        "num_iters": len(iter_losses),
        "first_iter_loss": iter_losses[0],
        "last_iter_loss": iter_losses[-1],
        "early_iter_losses": iter_losses[:MNIST_EARLY_ITERS],
        "test_loss": test_loss,
        "test_acc": test_acc,
        "test_acc_pct": round(test_acc * 100.0, 2),
        "passes_80pct": bool(test_acc >= MNIST_ACC_TARGET),
    }


def run_mnist_experiments() -> Dict[str, object] | None:
    ensure_dirs(REPORTS_DIR)
    if not download_mnist():
        print("  [mnist] MNIST unavailable (offline?) — skipped; committed reports/mnist_metrics.json kept.")
        return None
    x_tr, y_tr, x_te, y_te = load_mnist_numpy()
    runs = {m: train_mnist_one_epoch(x_tr, y_tr, x_te, y_te, init_method=m) for m in ("zero", "random", "he")}
    payload: Dict[str, object] = {
        "dataset": {
            "name": "MNIST (original IDX, LeCun et al.)",
            "n_train": int(len(x_tr)),
            "n_test": int(len(x_te)),
            "n_features": int(x_tr.shape[1]),
            "preprocessing": "IDX header parsed -> np.frombuffer uint8 -> float64 / 255 -> (N, 784); labels -> one-hot",
            "md5_verified": True,
        },
        "config": {
            "architecture": f"784 -> {MNIST_HIDDEN} (ReLU) -> 10 (Softmax + CrossEntropy)",
            "optimizer": f"SGD lr={MNIST_LR}",
            "batch_size": MNIST_BATCH_SIZE,
            "epochs": 1,
            "seed": DEFAULT_SEED,
        },
        "runs": runs,
        "summary": {
            "target_acc": MNIST_ACC_TARGET,
            "he_1ep_acc_pct": runs["he"]["test_acc_pct"],
            "random_1ep_acc_pct": runs["random"]["test_acc_pct"],
            "zero_1ep_acc_pct": runs["zero"]["test_acc_pct"],
            "passed": bool(runs["he"]["passes_80pct"]),
        },
    }
    dump_json(REPORTS_DIR / "mnist_metrics.json", payload)
    _write_report(REPORTS_DIR / "mnist_report.md", payload)
    return payload


def _write_report(path: pathlib.Path, payload: Dict[str, object]) -> None:
    ds, cfg, runs, sm = payload["dataset"], payload["config"], payload["runs"], payload["summary"]
    lines = [
        "# Original MNIST 1-Epoch Report (optional track, complements G4)",
        "",
        "G4 is judged on `load_digits` (the mission appendix calls it the small MNIST). This report repeats the same 1-epoch `>= 80%` check on the **original** MNIST so the result does not depend on that interpretation.",
        "",
        f"- **Dataset**: {ds['name']} - `{ds['n_train']}` train / `{ds['n_test']}` test, `{ds['n_features']}` features, MD5 verified",
        f"- **NumPy conversion**: {ds['preprocessing']}",
        f"- **Model**: `{cfg['architecture']}`, {cfg['optimizer']}, batch `{cfg['batch_size']}`, `1` epoch (`{runs['he']['num_iters']}` steps), seed `{cfg['seed']}`",
        "",
        "| Init | Loss iter 1 | Loss iter 100 | Loss last iter | Test Loss | 1-Epoch Test Acc | `>= 80%` |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in runs.items():
        e = r["early_iter_losses"]
        lines.append(
            f"| `{name}` | `{r['first_iter_loss']:.4f}` | `{e[min(99, len(e) - 1)]:.4f}` | `{r['last_iter_loss']:.4f}` | `{r['test_loss']:.4f}` | `{r['test_acc_pct']:.2f}%` | {'**PASS**' if r['passes_80pct'] else 'FAIL'} |"
        )
    lines += [
        "",
        f"- **Verdict**: He init reaches **`{sm['he_1ep_acc_pct']:.2f}%`** after 1 epoch (target `80%`): {'PASS' if sm['passed'] else 'FAIL'}.",
        "- Zero init stays at a constant prediction (symmetry: all hidden units identical and dead, only the output bias learns the class prior).",
        "- Data files are downloaded to `data/mnist/` (git-ignored); rerun with `python3 examples/mnist.py`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    payload = run_mnist_experiments()
    if payload is None:
        return
    for name, r in payload["runs"].items():
        print(f"  [MNIST 1ep] init={name:<7s} loss {r['first_iter_loss']:.4f}->{r['last_iter_loss']:.4f} test_acc={r['test_acc_pct']:6.2f}%")
    if not payload["summary"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
