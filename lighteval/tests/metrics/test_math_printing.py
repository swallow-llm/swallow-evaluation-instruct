"""
Tests for safe_str, which converts extracted predictions into Maj@K voting keys without raising.
"""

import time

import pytest
import sympy
from sympy.core.evalf import PrecisionExhausted
from sympy.parsing import parse_expr

from lighteval.metrics.dynamic_metrics import multilingual_extractive_match_metric
from lighteval.metrics.metrics import Metrics
from lighteval.metrics.utils.math_printing import (
    SAFE_STR_CONVERSION_ERROR,
    SAFE_STR_TIMEOUT_ERROR,
    safe_str,
)
from lighteval.tasks.requests import Doc


x = sympy.Symbol("x")


@pytest.fixture
def broken_term_ordering(monkeypatch):
    """Simulates evalf failure while str() sorts the terms of Add."""

    def raise_precision_exhausted(self, *args, **kwargs):
        raise PrecisionExhausted("simulated")

    monkeypatch.setattr(sympy.Expr, "as_ordered_terms", raise_precision_exhausted)


@pytest.fixture
def slow_term_ordering(monkeypatch):
    """Simulates very slow evalf while str() sorts the terms of Add."""

    def sleep(self, *args, **kwargs):
        time.sleep(5)

    monkeypatch.setattr(sympy.Expr, "as_ordered_terms", sleep)


class Unprintable:
    def __str__(self):
        raise RuntimeError("cannot print")


class SlowPrintable:
    def __str__(self):
        time.sleep(5)
        return "slow"


class TestSafeStrNoRegression:
    """safe_str must be identical to str() whenever str() succeeds."""

    @pytest.mark.parametrize(
        "obj",
        [
            "2025¹⁰⁰/2026",
            "\\frac{1}{2}",
            sympy.Integer(42),
            sympy.Rational(2025**100, 2026),
            sympy.Float("3.14159"),
            x + 1,
            sympy.sqrt(2) * x + sympy.pi,
            # unevaluated Add: str() sorts the terms, sstr(order="none") would not
            parse_expr("1 + x", evaluate=False),
            parse_expr("2025**100/2026 + pi", evaluate=False),
            sympy.FiniteSet(1, 2, 3),
            sympy.Eq(x, 2),
            sympy.Interval(0, 1),
        ],
    )
    def test_same_as_str(self, obj):
        assert safe_str(obj) == str(obj)


class TestSafeStrFallback:
    def test_precision_exhausted_falls_back_to_order_none(self, broken_term_ordering):
        expr = parse_expr("1 + x", evaluate=False)
        with pytest.raises(PrecisionExhausted):
            str(expr)
        assert safe_str(expr) == "1 + x"

    def test_real_precision_exhausted_falls_back_to_order_none(self):
        # from IMO-AnswerBench: str() sorts the terms of Add and evalf of the floor runs out of precision
        expr = parse_expr("floor(2025**100/2026) + 1", evaluate=False)
        with pytest.raises(PrecisionExhausted):
            str(expr)
        assert safe_str(expr) == "floor(2025**100/2026) + 1"

    def test_timeout_falls_back_to_order_none(self, slow_term_ordering):
        expr = parse_expr("1 + x", evaluate=False)
        assert safe_str(expr) == "1 + x"

    def test_fallback_is_deterministic(self, broken_term_ordering):
        expr1 = parse_expr("2025**100/2026 + pi", evaluate=False)
        expr2 = parse_expr("2025**100/2026 + pi", evaluate=False)
        assert safe_str(expr1) == safe_str(expr2)

    def test_conversion_error(self):
        assert safe_str(Unprintable()) == SAFE_STR_CONVERSION_ERROR

    def test_timeout_error(self):
        assert safe_str(SlowPrintable()) == SAFE_STR_TIMEOUT_ERROR


class TestExtractiveMatchWithSafeStr:
    def test_return_extracted_predictions_does_not_raise(self, monkeypatch):
        # Extraction itself also sorts terms, so stub it out and break str() only afterwards
        def fake_extract(pred, *args, **kwargs):
            return [parse_expr("1 + x", evaluate=False)] if "boxed" in pred else [sympy.Integer(2)]

        monkeypatch.setattr("lighteval.metrics.dynamic_metrics.extract_target_from_pred", fake_extract)
        monkeypatch.setattr(
            "lighteval.metrics.dynamic_metrics.compare_gold_target", lambda gold, pred, *args, **kwargs: False
        )
        monkeypatch.setattr(
            sympy.Expr, "as_ordered_terms", lambda self, *args, **kwargs: (_ for _ in ()).throw(PrecisionExhausted())
        )

        metric = multilingual_extractive_match_metric()
        doc = Doc(query="", choices=["$2$"], gold_index=0)
        score, extractions = metric.sample_level_fn(
            golds=["$2$"],
            predictions=["The answer is $\\boxed{1 + x}$"],
            formatted_doc=doc,
            return_extracted_predictions=True,
        )
        assert score == 0.0
        assert extractions == ["1 + x"]
        # specific must be written with the same voting keys (used by reasoning stability diagnostics)
        assert doc.specific["extracted_predictions"] == extractions
        assert doc.specific["extracted_golds"] == ["2"]

    @pytest.mark.parametrize(
        "prediction,expected",
        [
            ("\\boxed{2025¹⁰⁰/2026}", ["2025¹⁰⁰/2026"]),
            ("The answer is $\\boxed{\\frac{2025^{100}}{2026}}$", ["2025**100/2026", "\\frac{2025^{100}}{2026}"]),
            ("The answer is 2025¹⁰⁰/2026", ["2025", "2025"]),
        ],
    )
    def test_extractions_unchanged(self, prediction, expected):
        """Voting keys and specific must stay the same as before introducing safe_str."""
        metric = Metrics.latex_gold_metric.value
        doc = Doc(query="", choices=["$1$"], gold_index=0)
        _, extractions = metric.sample_level_fn(
            golds=["$1$"], predictions=[prediction], formatted_doc=doc, return_extracted_predictions=True
        )
        assert extractions == expected
        assert doc.specific["extracted_predictions"] == expected
