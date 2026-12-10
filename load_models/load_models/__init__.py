"""
Computes time trends of labelled surface load models.
"""

from . import studies, study_preparation
from .contracts import BatchPolicy, CompactRunResult, CompactRunSpec
from .grace_inputs import load_grace_solution
from .pipeline import run_compact_pipeline
from .responses import PreparedResponse, prepare_response
from .trends import GridCollection, compute_grace_trend, compute_time_trend, decimal_years

__all__ = [
    "studies",
    "study_preparation",
    "BatchPolicy",
    "CompactRunResult",
    "CompactRunSpec",
    "run_compact_pipeline",
    "PreparedResponse",
    "prepare_response",
    "GridCollection",
    "compute_grace_trend",
    "compute_time_trend",
    "decimal_years",
    "load_grace_solution",
]
