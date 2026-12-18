"""Errors and warnings of UComp (stop() and warning() in the R package)."""


class UCompError(ValueError):
    """Error of a UComp function: the message is the text of R's stop()."""


class UCompWarning(UserWarning):
    """Warning of a UComp function: the message is the text of R's warning()."""
