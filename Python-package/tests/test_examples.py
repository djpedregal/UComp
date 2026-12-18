"""Every exported function and class has a docstring with its sections, and
the code of its "Examples" section runs (as R CMD check runs the examples of
the help pages)."""

import inspect
import re

import matplotlib
import pytest

import UComp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPORTED = [n for n in UComp.__all__ if n not in ("UCompError", "UCompWarning")]


def examples(doc):
    """Lines of code (>>> and ...) of the Examples section."""
    part = re.split(r"\n\s*Examples\n\s*-+\n", doc)
    assert len(part) == 2, "no Examples section"
    code = [re.sub(r"^\s*(>>>|\.\.\.) ?", "", s) for s in part[1].split("\n")
            if re.match(r"^\s*(>>>|\.\.\.)", s)]
    assert code, "empty Examples section"
    return "\n".join(code)


@pytest.mark.parametrize("name", EXPORTED)
def test_help_and_examples(name):
    doc = inspect.getdoc(getattr(UComp, name))
    assert doc, name + ": no docstring"
    assert re.search(r"\nSee Also\n-+\n", doc), name + ": no See Also section"
    exec(examples(doc), {})
    plt.close("all")
