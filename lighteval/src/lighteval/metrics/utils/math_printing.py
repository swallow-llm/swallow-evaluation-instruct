"""Utilities for printing extracted math expressions (sympy objects) into strings."""

import logging

import sympy

from lighteval.utils.timeout import timeout


logger = logging.getLogger(__name__)

SAFE_STR_TIMEOUT_SECONDS = 5
SAFE_STR_TIMEOUT_ERROR = "TIMEOUT_ERROR"
SAFE_STR_CONVERSION_ERROR = "STR_CONVERSION_ERROR"


@timeout(SAFE_STR_TIMEOUT_SECONDS)
def _str_with_timeout(obj) -> str:
    return str(obj)


@timeout(SAFE_STR_TIMEOUT_SECONDS)
def _sstr_unordered_with_timeout(obj) -> str:
    return sympy.sstr(obj, order="none")


def safe_str(obj) -> str:
    """Converts obj into str without raising.

    Tries str(obj) first, then sstr(obj, order="none"), each with a timeout.
    Returns SAFE_STR_TIMEOUT_ERROR or SAFE_STR_CONVERSION_ERROR if both fail.
    Do not call this inside another @timeout function, as the signal-based timeouts would interfere.
    """
    timed_out = False
    try:
        return _str_with_timeout(obj)
    except TimeoutError:
        timed_out = True
    except Exception as e:
        logger.warning(f"str() failed on {type(obj).__name__} with {type(e).__name__}")

    try:
        return _sstr_unordered_with_timeout(obj)
    except TimeoutError:
        timed_out = True
    except Exception as e:
        logger.warning(f"sstr(order='none') failed on {type(obj).__name__} with {type(e).__name__}")

    if timed_out:
        logger.warning(f"Timeout when converting {type(obj).__name__} to str")
        return SAFE_STR_TIMEOUT_ERROR
    return SAFE_STR_CONVERSION_ERROR
