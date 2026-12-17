"""Download the C++ dependencies of UComp._core into cpp/ (GitHub Actions, sdist).

* cpp/armadillo  Armadillo (official release, the version of the R package's
                 RcppArmadillo): include/ plus LICENSE.txt and NOTICE.txt,
                 required by its Apache 2.0 license (they go into the sdist)
* cpp/openblas   with --openblas: the OpenBLAS release for Windows x64
                 (bin/libopenblas.dll, lib/libopenblas.lib, 32-bit integers)

Nothing is downloaded if the folder already exists. Uses curl (present on
the GitHub runners and in the manylinux containers).

    python dev/get_deps.py [--openblas]
"""

import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ARMADILLO = "15.6.0"
OPENBLAS = "0.3.34"
CPP = Path(__file__).resolve().parent.parent / "cpp"


def download(url, dest):
    subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(dest), url], check=True)


def armadillo():
    out = CPP / "armadillo"
    if out.exists():
        print("get_deps: cpp/armadillo already there")
        return
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / "armadillo.tar.xz"
        download("https://sourceforge.net/projects/arma/files/armadillo-%s.tar.xz/download"
                 % ARMADILLO, tar)
        with tarfile.open(tar) as t:
            try:
                t.extractall(tmp, filter="data")
            except TypeError:           # Python without extraction filters
                t.extractall(tmp)
        src = Path(tmp) / ("armadillo-" + ARMADILLO)
        shutil.copytree(src / "include", out / "include")
        for f in ("LICENSE.txt", "NOTICE.txt"):
            shutil.copyfile(src / f, out / f)
    print("get_deps: Armadillo %s in cpp/armadillo" % ARMADILLO)


def openblas():
    out = CPP / "openblas"
    if out.exists():
        print("get_deps: cpp/openblas already there")
        return
    with tempfile.TemporaryDirectory() as tmp:
        z = Path(tmp) / "openblas.zip"
        download("https://github.com/OpenMathLib/OpenBLAS/releases/download/v%s/"
                 "OpenBLAS-%s-x64.zip" % (OPENBLAS, OPENBLAS), z)
        with zipfile.ZipFile(z) as f:
            f.extractall(out)
    print("get_deps: OpenBLAS %s in cpp/openblas" % OPENBLAS)


if __name__ == "__main__":
    armadillo()
    if "--openblas" in sys.argv[1:]:
        openblas()
