"""NEO JASP Mixed Models Python module (`jaspMixedModelsNeo`)."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import jasp

from ._options import (
    MixedModelsBGLMMOptions,
    MixedModelsBLMMOptions,
    MixedModelsGLMMOptions,
    MixedModelsLMMOptions,
)
from .bayesian import mixed_models_bglmm, mixed_models_blmm
from .frequentist import mixed_models_glmm, mixed_models_lmm

_UI_DIR = Path(str(files("jasp_mixed_models") / "jaspMixedModelsNeo"))

MODULE = jasp.JaspModule(
    name="jaspMixedModelsNeo",
    version="0.1.0",
    analyses={
        "MixedModelsLMM": mixed_models_lmm,
        "MixedModelsGLMM": mixed_models_glmm,
        "MixedModelsBLMM": mixed_models_blmm,
        "MixedModelsBGLMM": mixed_models_bglmm,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "MixedModelsLMMOptions",
    "MixedModelsGLMMOptions",
    "MixedModelsBLMMOptions",
    "MixedModelsBGLMMOptions",
    "mixed_models_lmm",
    "mixed_models_glmm",
    "mixed_models_blmm",
    "mixed_models_bglmm",
]
