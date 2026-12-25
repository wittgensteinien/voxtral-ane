#!/usr/bin/env python3
"""Wrapper de compatibilité vers export.export_voxtral_decoder ; le code canonique est dans export/."""
from pathlib import Path
import importlib
import runpy
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_TARGET = 'export.export_voxtral_decoder'

if __name__ == "__main__":
    runpy.run_module(_TARGET, run_name="__main__", alter_sys=True)
else:
    _module = importlib.import_module(_TARGET)
    sys.modules[__name__] = _module
    globals().update(_module.__dict__)
