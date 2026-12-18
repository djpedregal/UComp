"""The Python code of README.md runs (the page of the package on PyPI)."""

import re
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

README = Path(__file__).resolve().parent.parent / "README.md"


@pytest.mark.skipif(not README.exists(), reason="README.md not found")
def test_readme_examples(capsys):
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.S)
    assert blocks, "no Python code in README.md"
    for code in blocks:
        exec(code, {})
    plt.close("all")
    out = capsys.readouterr().out
    assert "Summary statistics:" in out and "Log-Likelihood" in out
