"""Cost-aware evasion testing and hardening for tabular fraud, bot and abuse models."""

from .attack import Attacker, Evasion, evaluate
from .constraints import Constraints, FeatureRule
from .harden import adversarial_training, compare
from .model import feature_importance, scorer, thresholds
from .report import format_attack, format_compare

__version__ = "0.1.0"
__all__ = ["Attacker", "Constraints", "Evasion", "FeatureRule", "adversarial_training", "compare", "evaluate", "feature_importance",
           "format_attack", "format_compare", "scorer", "thresholds"]
