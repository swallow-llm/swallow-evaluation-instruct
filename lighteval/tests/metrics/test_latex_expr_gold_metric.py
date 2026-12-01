"""
Tests for Metrics.latex_expr_gold_metric.
"""

import pytest

from lighteval.metrics.dynamic_metrics import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    multilingual_extractive_match_metric,
)
from lighteval.tasks.requests import Doc
from lighteval.utils.language import Language
from lighteval.utils.utils import wrap_gold


def compare_latex_expr_gold_metric(golds: list[str], pred: str, precision: int = 5):
    """Helper function mirroring Metrics.latex_gold_metric configuration."""
    return multilingual_extractive_match_metric(
        language=Language.ENGLISH,
        fallback_mode="first_match",
        precision=precision,
        gold_extraction_target=(LatexExtractionConfig(),),
        pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig(boxed_match_priority=0)),
        aggregation_function=max
    ).sample_level_fn(
        golds=list(map(wrap_gold, golds)),
        predictions=[pred],
        formatted_doc=Doc(choices=list(map(wrap_gold, golds)), query="", gold_index=0)
    )


@pytest.mark.parametrize(
    "golds,pred,expected",
    [
        # You can specify multiple golds: prediction is correct if it matches any of them.
        # U1: Exact match with boxed expression
        ([r"$\boxed{\dfrac{x}{y}}$"], r"Final answer is: $\frac{x}{y}$", 1.0),
        # U2: Multiple formulas, order insensitive match
        ([r"$Q(x)=2x-2, Q(x)=-2$"], r"\boxed{Q(x)=-2, Q(x)=2x-2}", 1.0),
        # U3: One formula correct, one incorrect
        ([r"$Q(x)=2x-2, Q(x)=-3$"], r"\boxed{Q(x)=-2, Q(x)=2x-2}", 0.0),
        # U4: Sets of numbers (order insensitive), prediction is wrapped in a box.
        ([r"2,1,3,0.5,1/3"], r"\boxed{1,2,3,1/3,0.5}", 1.0),
        # U5: Sets of numbers, prediction is configured as set as well, but not wrapped in a box.
        ([r"1,2,3,0.5,1/3"], r"${1,2,3,1/3,0.5}$", 1.0),
        # U6: Integer.
        ([r"8109"], r"\boxed{8109}", 1.0),
        # U7: Raw integers
        ([r"8109"], r"8109", 1.0),
        # U8: Raw integers, prediction is wrapped in LaTeX
        ([r"8109"], r"$8109$", 1.0),
        # U9: Single variable, prediction is wrapped in a box.
        ([r"$y$"], r"$\boxed{y}$", 1.0),
        # U10: Single variable, ground truth is not wrapped in a box, prediction is wrapped in a box.
        ([r"z"], r"\boxed{z}", 1.0),
        # U11: More complex expression, prediction is wrapped in a box.
        ([r"$\lfloor \frac{\sqrt{5}+1}{2}n \rfloor$"], r"\boxed{\lfloor \frac{1+\sqrt5}{2}n \rfloor}", 1.0),
        # F1: Number sequence. As latex2sympy-extended doesn't support sequences, we fall back to string match.
        ([r"$1,2,\ldots, 1235$"], r"\boxed{1,2,\ldots, 1235}", 1.0),
        # F2: Number sequence. We can't apply semantical equivalence matching.
        ([r"$1,2,\ldots, 1235$"], r"\boxed{1,2,3,\ldots, 1235}", 0.0),
        # F3: Logical operators. latex2sympy-extended doesn't support logical operators, so we fall back to string match.
        ([r"${(c,v)\mid c>1\land v>1}$", r"${(c,v): c>1 \land v>1}$"], r"\boxed{{(c,v)\mid c>1\land v>1}}", 1.0),
        ([r"${(c,v)\mid c>1\land v>1}$"], r"\boxed{{(c,v): c>1\land v>1}}", 0.0),
        ([r"${(c,v)\mid c>1\land v>1}$"], r"\boxed{{(s,t)\mid s>1\land t>1}}", 0.0),
    ],
)
def test_latex_expr_gold_metric_cases(golds, pred, expected):
    assert compare_latex_expr_gold_metric(golds, pred) == expected