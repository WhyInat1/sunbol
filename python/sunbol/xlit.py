"""IndicXlit (Indian script -> Roman letters): checks Sunbol's Roman spelling of code-mixed output.

The runtime never unpickles: it loads weights converted once into safetensors-like
numpy archives (``indicxlit-indic-en.npz``) by ``sunbol._dev.convert_indicxlit``.
When the converted file is absent, ``load_default`` raises and Sunbol keeps its
own rule spelling without a check, with the ``xlit_unavailable`` warning.
"""

from __future__ import annotations

from typing import List, Sequence

from .errors import ModelUnavailable

__all__ = ["load_default"]


def load_default():
    from .xlit_model import IndicXlitModel, converted_path

    p = converted_path()
    if p is None:
        raise ModelUnavailable("IndicXlit is not converted on this machine", param="script")
    return IndicXlitModel(p)
