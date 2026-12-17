"""Neutral safe parser for math expressions.

Used by the oracle and by math_v2 so that neither ever hands untrusted completion
text to SymPy's ``parse_expr`` (which evals its input). This module only cleans
input and calls SymPy safely: it contains no answer semantics.

- Character allowlist: letters, digits, arithmetic operators, parentheses, commas,
  dots and spaces. Quotes, underscores, slashes, brackets, backslashes, colons and
  semicolons can never reach eval.
- Length cap.
- ``global_dict`` is SymPy's public namespace with ``__builtins__`` emptied, so
  ``open``, ``eval``, ``__import__`` and friends are not reachable.
"""

from __future__ import annotations

from typing import Any

MAX_LEN = 200
_ALLOWED = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-*/^()., ")

_GLOBAL_DICT: dict[str, Any] | None = None


def clean_expression(text: str) -> str | None:
    """Return the stripped expression if it passes the allowlist and length cap."""
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s or len(s) > MAX_LEN:
        return None
    if any(ch not in _ALLOWED for ch in s):
        return None
    return s


def _sympy_namespace() -> dict[str, Any]:
    import sympy

    ns = {name: getattr(sympy, name) for name in dir(sympy) if not name.startswith("_")}
    ns["__builtins__"] = {}
    return ns


def safe_parse_expr(text: str, transformations: tuple) -> Any | None:
    """Parse ``text`` with SymPy under the allowlist and an empty builtins dict.

    Returns the parsed SymPy expression, or None if the text is rejected or cannot
    be parsed. Never raises.
    """
    global _GLOBAL_DICT
    cleaned = clean_expression(text)
    if cleaned is None:
        return None
    if _GLOBAL_DICT is None:
        _GLOBAL_DICT = _sympy_namespace()
    from sympy.parsing.sympy_parser import parse_expr

    try:
        return parse_expr(
            cleaned,
            local_dict={},
            global_dict=dict(_GLOBAL_DICT),
            transformations=transformations,
        )
    except Exception:
        return None
