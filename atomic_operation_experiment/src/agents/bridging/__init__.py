"""
Semantic bridging agents for the text-to-SQL pipeline.

These agents bridge the gap between question semantics and SQL constructs:
- Resolve natural values to database values
- Infer calculations and derived fields

Agent execution order:
1. ValueResolver - Resolve values to DB values
2. CalculationInferencer - Infer needed calculations
"""

from .value_resolver import ValueResolver
from .calculation_inferencer import CalculationInferencer

__all__ = [
    "ValueResolver",
    "CalculationInferencer"
]
