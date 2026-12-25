#!/usr/bin/env python3
"""Wrapper de compatibilité vers eval.prepare_generalization_audio ; le code canonique est dans eval/."""
from pathlib import Path
import importlib
import runpy
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_TARGET = 'eval.prepare_generalization_audio'

if __name__ == "__main__":
    runpy.run_module(_TARGET, run_name="__main__", alter_sys=True)
else:
    _module = importlib.import_module(_TARGET)
    sys.modules[__name__] = _module
    globals().update(_module.__dict__)
