"""Evaluator classes."""

from ops_multi_modal.evaluation.evaluator import ClassifierEvaluator
from ops_multi_modal.evaluation.presage_degs import compute_or_load_presage_degs
from ops_multi_modal.evaluation.presage_evaluator import PresageEvaluatorWrapper
from ops_multi_modal.evaluation.presage_paper_evaluator import (
    Evaluator as PresagePaperEvaluator,
)

__all__ = [
    "ClassifierEvaluator",
    "PresageEvaluatorWrapper",
    "PresagePaperEvaluator",
    "compute_or_load_presage_degs",
]
