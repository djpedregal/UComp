"""UComp: automatic UC, ETS and TETS time series models.

Python version of the R package UComp 7, with the same functions, arguments
and results, on the same C++ core.

Functions (as in R): ``ETS``, ``ETSsetup``, ``ETSforecast``, ``ETSestim``,
``ETSvalidate``, ``ETScomponents``; ``TETS``, ``TETSsetup``,
``TETSforecast``, ``TETSestim``, ``TETSvalidate``, ``TETScomponents``;
``UC``, ``UCsetup``, ``UCforecast``, ``UCcommand``, ``UCestim``,
``UCvalidate``, ``UCcomponents``, ``UCfilter``, ``UCsmooth``, ``UCdisturb``,
``UChp``, ``getp0``, ``coef`` and the class ``UComp``; the tools
``box_cox``, ``inv_box_cox``, ``auxInvBoxCox``, ``invBoxCox``, ``Accuracy``,
``slide``, ``slideAux``, ``plotSlide``, ``tests``, ``tsDisplay``,
``sumStats``, ``gaussTest``, ``ident``, ``plotBar``, ``plotAcfPacf``,
``cusum`` and ``varTest``; and ``load_data`` (the datasets of the R
package). The verbs return an updated copy of the
model (``m2 = ETSestim(m1)`` leaves ``m1`` unchanged, as in R). Errors raise
``UCompError`` with the message of R; warnings of R are ``UCompWarning``.
"""

from . import _core  # noqa: F401  (the C++ core, loaded first)
from ._data import load_data
from ._errors import UCompError, UCompWarning
from ._ets import ETS, ETScomponents, ETSestim, ETSforecast, ETSsetup, ETSvalidate
from ._tools import (Accuracy, auxInvBoxCox, box_cox, cusum, gaussTest, ident, inv_box_cox,
                     invBoxCox, plotAcfPacf, plotBar, plotSlide, slide, slideAux, sumStats,
                     tests, tsDisplay, varTest)
from ._tets import TETS, TETScomponents, TETSestim, TETSforecast, TETSsetup, TETSvalidate
from ._uc import (UC, UChp, UCcommand, UCcomponents, UCdisturb, UCestim, UCfilter,
                  UCforecast, UComp, UCsetup, UCsmooth, UCvalidate, coef, getp0)

__version__ = "7.0.0"
__all__ = ["ETS", "ETSsetup", "ETSforecast", "ETSestim", "ETSvalidate", "ETScomponents",
           "TETS", "TETSsetup", "TETSforecast", "TETSestim", "TETSvalidate", "TETScomponents",
           "UC", "UCsetup", "UCforecast", "UCcommand", "UCestim", "UCvalidate",
           "UCcomponents", "UCfilter", "UCsmooth", "UCdisturb", "UChp", "getp0", "coef",
           "UComp", "box_cox", "inv_box_cox", "auxInvBoxCox", "invBoxCox", "Accuracy", "slide",
           "slideAux", "plotSlide", "tests", "tsDisplay", "sumStats", "gaussTest", "ident",
           "plotBar", "plotAcfPacf", "cusum", "varTest", "load_data", "UCompError", "UCompWarning"]
