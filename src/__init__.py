"""
src/__init__.py
---------------
Package initialiser for the `src` module.

Exposes top-level convenience imports so that downstream scripts can import
directly from `src` without knowing the internal module layout.
"""

from src.data_pipeline import DataPipeline          # noqa: F401
from src.features import FeatureEngineer             # noqa: F401
from src.model import build_lstm_model               # noqa: F401
