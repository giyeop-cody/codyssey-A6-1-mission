"""README §5 의 모듈 사용 예시가 실제로 실행되는지 검증한다 (문서-코드 불일치 방지, 2026-10-11 추가)."""
from __future__ import annotations

import contextlib
import io
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _python_blocks() -> list[str]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    section = text[text.index("## 5. 모듈 사용 예시"): text.index("## 6.")]
    return re.findall(r"```python\n(.*?)```", section, flags=re.S)


def test_readme_has_per_module_examples():
    assert len(_python_blocks()) >= 4  # Tensor, gradcheck, layers/init, losses/optimizers


def test_readme_examples_run_and_print_expected():
    outputs = []
    for code in _python_blocks():
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<README>", "exec"), {"__name__": "__readme__"})
        outputs.append(buf.getvalue().strip())
    assert outputs[0] == "(2, 2) (2,)"
    passed, err = outputs[1].split()
    assert passed == "True" and float(err) <= 1e-7
    assert outputs[2].splitlines()[0] == "0.051 0.051"
    assert outputs[2].splitlines()[1] == "(5, 10) True"
    assert float(outputs[3]) < 0.1
