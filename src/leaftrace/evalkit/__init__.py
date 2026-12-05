"""LeafTrace Phase 3 evaluation toolkit."""
from __future__ import annotations

from leaftrace.evalkit.baselines import (
    BaselinePrediction,
    a_star_otsu_lesion,
    always_zero_ratio,
    fixed_mean_ratio,
)
from leaftrace.evalkit.metrics import (
    MaskEvalResult,
    binary_dice,
    defined_lesion_dice,
    edge_lesion_recall,
    evaluate_mask_pair,
    lins_ccc,
    load_manual_mask_012,
    paired_defined_lesion_dice,
)
from leaftrace.evalkit.perturb import (
    PERTURBATION_NAMES,
    apply_perturbation,
    linear_to_srgb,
    srgb_to_linear,
)
from leaftrace.evalkit.stats import (
    cluster_bootstrap_ci,
    four_tier_verdict,
    paired_cluster_bootstrap_diff,
    wilson_ci,
)

__all__ = [
    "PERTURBATION_NAMES",
    "BaselinePrediction",
    "MaskEvalResult",
    "a_star_otsu_lesion",
    "always_zero_ratio",
    "apply_perturbation",
    "binary_dice",
    "cluster_bootstrap_ci",
    "defined_lesion_dice",
    "edge_lesion_recall",
    "evaluate_mask_pair",
    "fixed_mean_ratio",
    "four_tier_verdict",
    "linear_to_srgb",
    "lins_ccc",
    "load_manual_mask_012",
    "paired_cluster_bootstrap_diff",
    "paired_defined_lesion_dice",
    "srgb_to_linear",
    "wilson_ci",
]
