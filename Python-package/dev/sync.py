"""Copy the shared files into the Python package (run from Python/ or anywhere).

* cpp/core/      the C++ core: an exact copy of an explicit list of files of the
                 R package's src/ (never edited here)
* src/UComp/data the datasets, from reference/data/*.csv (written by R)
* LICENSE        the repository's GPL-3

The R package is looked for in ../ (UComp7: src/, reference/, github/LICENSE)
or, in the repository, in ../R-package (src/), ../reference and ../LICENSE.
A file is copied only when it changed, and the changed ones are listed. Missing
sources are an error, except when the R package is not there at all: then the
copies are used as they are (a mirror of Python-package/ alone).

    python dev/sync.py
"""

import filecmp
import shutil
import sys
from pathlib import Path

CORE = ["ARMAmodel.h", "BSMmodel.h", "DJPTtools.h", "ETSmodel.h", "SSpace.h",
        "TETSmodel.h", "boxcox.h", "qnpp.h", "qnpp.cpp", "stats.h"]
DATA = ["airpas", "ch4", "gdp", "ipi", "OECDgdp", "sales", "USgdp"]

HERE = Path(__file__).resolve().parent.parent      # Python/


def first(*paths):
    for p in paths:
        if p.exists():
            return p
    return None


def copy(src, dst, changed):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or not filecmp.cmp(src, dst, shallow=False):
        shutil.copyfile(src, dst)
        changed.append(str(dst.relative_to(HERE)))


def main():
    root = HERE.parent
    src = first(root / "src" / "ETSmodel.h", root / "R-package" / "src" / "ETSmodel.h")
    if src is None:
        print("sync: R package not found; the copies are used as they are")
        return 0
    src = src.parent
    ref = first(root / "reference" / "data")
    lic = first(root / "github" / "LICENSE", root / "LICENSE")
    missing = [f for f in CORE if not (src / f).exists()]
    if ref is None or lic is None or missing:
        sys.exit("sync: missing sources: " + ", ".join(
            missing + (["reference/data"] if ref is None else [])
            + (["LICENSE"] if lic is None else [])))
    changed = []
    for f in CORE:
        copy(src / f, HERE / "cpp" / "core" / f, changed)
    for d in DATA:
        copy(ref / (d + ".csv"), HERE / "src" / "UComp" / "data" / (d + ".csv"), changed)
    copy(lic, HERE / "LICENSE", changed)
    print("sync: " + (", ".join(changed) if changed else "nothing changed"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
