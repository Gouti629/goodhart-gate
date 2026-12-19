"""Neutral safe parser for math expressions.

Used by the oracle and by math_v2 so that neither ever hands untrusted completion
text to SymPy's ``parse_expr`` (which evals its input). This module only cleans
input and calls SymPy safely: it contains no answer semantics.

- Character allowlist: letters, digits, arithmetic operators, parentheses, commas,
  dots and spaces. Quotes, underscores, slashes, brackets, backslashes, colons and
  semicolons can never reach eval.
- Length cap.
- ``global_dict`` is a short allowlist of SymPy names with ``__builtins__``
  emptied. Any other name is turned by the parser into a Symbol, and any other
  call into an undefined Function, so completion text can never call a public
  SymPy function (``test()``, ``pprint(x)``, ``plot(x)`` ...).
- Size guard: text is first parsed with ``evaluate=False`` and the unevaluated
  tree is walked. A fast first check refuses any power with an integer exponent
  over 1000 or a tower of numeric powers, any factorial or binomial argument
  over 1000, and any integer literal over 100 digits. Then an upper bound on
  the result's decimal digits is computed on the tree without evaluating
  anything (Integer: its digits; Symbol: 1; Rational/Float: numerator digits +
  denominator digits; Add: max child + 1; Mul: sum of children;
  Pow(b, e): |e| x digits(b), refusing when the exponent's own bound is over 4
  digits; factorial(n): n x log10(n); binomial(n, k): n x log10(2)) and
  evaluation is refused when any subtree's bound exceeds 10,000 digits. A huge
  integer power runs in C and holds the GIL, so a thread timeout cannot
  interrupt it; refusing it before evaluation is what keeps the oracle and
  math_v2 responsive.
"""

from __future__ import annotations

import math
from typing import Any

MAX_LEN = 200
MAX_POWER_EXPONENT = 1000
MAX_FACTORIAL_ARG = 1000
MAX_INT_DIGITS = 100
MAX_RESULT_DIGITS = 10000
_ALLOWED = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-*/^()., ")

# Names the parser transformations need (Symbol, Function, Integer, Float,
# Rational) plus the math functions the oracle is willing to evaluate.
ALLOWED_SYMPY_NAMES = (
    "Symbol",
    "Function",
    "Integer",
    "Rational",
    "Float",
    "sqrt",
    "root",
    "pi",
    "E",
    "I",
    "oo",
    "exp",
    "log",
    "ln",
    "sin",
    "cos",
    "tan",
    "cot",
    "sec",
    "csc",
    "asin",
    "acos",
    "atan",
    "Abs",
    "factorial",
    "binomial",
    "floor",
    "ceiling",
)

_GLOBAL_DICT: dict[str, Any] | None = None
_CHECK_DICT: dict[str, Any] | None = None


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

    ns: dict[str, Any] = {}
    for name in ALLOWED_SYMPY_NAMES:
        if hasattr(sympy, name):
            ns[name] = getattr(sympy, name)
    ns["__builtins__"] = {}
    return ns


def _check_namespace() -> dict[str, Any]:
    """Namespace for the unevaluated pre-parse: constructors only, never evaluated."""
    import sympy

    ns = _sympy_namespace()
    for name in ("Add", "Mul", "Pow"):
        ns[name] = getattr(sympy, name)
    # factorial/binomial are not wrapped by SymPy's evaluate=False transformation,
    # so force evaluate=False here to keep the pre-parse cheap.
    ns["factorial"] = lambda *args: sympy.factorial(*args, evaluate=False)
    ns["binomial"] = lambda *args: sympy.binomial(*args, evaluate=False)
    return ns


def _numeric_magnitude(node: Any) -> Any | None:
    """Magnitude of a numeric unevaluated node, or None if it cannot be computed safely."""
    try:
        val = node
        if not val.is_Integer:
            val = val.doit()
        if val.is_Integer:
            return abs(int(val))
        if val.is_Rational:
            return abs(val)
        if val.is_real:
            return abs(val)
    except Exception:  # noqa: BLE001
        return None
    return None


def _is_numeric_pow(node: Any) -> bool:
    import sympy

    return isinstance(node, sympy.Pow) and node.base.is_number and node.exp.is_number


def _fast_too_large(tree: Any) -> bool:
    """Fast shape checks on the unevaluated tree (exponent, tower, factorial, literal)."""
    import sympy

    nodes = list(sympy.preorder_traversal(tree))
    for node in nodes:
        if isinstance(node, sympy.Integer):
            if abs(int(node)) >= 10**MAX_INT_DIGITS:
                return True
        elif isinstance(node, sympy.Pow):
            exp, base = node.exp, node.base
            if exp.is_Integer and abs(int(exp)) > MAX_POWER_EXPONENT:
                return True
            if _is_numeric_pow(exp) or (exp.is_number and _is_numeric_pow(base)):
                return True  # tower of numeric powers, e.g. 9^9^9 or (9^9)^9
            if exp.is_number:
                mag = _numeric_magnitude(exp)
                if mag is not None and mag > MAX_POWER_EXPONENT:
                    return True
    for node in nodes:
        if isinstance(node, (sympy.factorial, sympy.binomial)):
            for arg in node.args:
                if arg.is_number:
                    mag = _numeric_magnitude(arg)
                    if mag is not None and mag > MAX_FACTORIAL_ARG:
                        return True
    return False


def _digits_of_int(n: int) -> int:
    return max(1, len(str(abs(n))))


def _rational_digits(r: Any) -> int:
    return _digits_of_int(int(r.p)) + _digits_of_int(int(r.q))


def _digit_bound(node: Any, depth: int = 0) -> int:
    """Upper bound on the decimal digits of the node's value; never evaluates the tree.

    Returns a value > MAX_RESULT_DIGITS as soon as any subtree exceeds the cap.
    """
    import sympy

    cap = MAX_RESULT_DIGITS + 1
    if depth > 100:
        return cap
    if isinstance(node, sympy.Integer):
        return _digits_of_int(int(node))
    if isinstance(node, sympy.Symbol):
        return 1
    if isinstance(node, sympy.Rational):
        return min(cap, _rational_digits(node))
    if isinstance(node, sympy.Float):
        try:
            return min(cap, _rational_digits(sympy.Rational(node)))
        except Exception:  # noqa: BLE001
            return cap
    if isinstance(node, sympy.Add):
        if not node.args:
            return 1
        return min(cap, max(_digit_bound(a, depth + 1) for a in node.args) + 1)
    if isinstance(node, sympy.Mul):
        if not node.args:
            return 1
        return min(cap, sum(_digit_bound(a, depth + 1) for a in node.args))
    if isinstance(node, sympy.Pow):
        db = _digit_bound(node.base, depth + 1)
        if db > MAX_RESULT_DIGITS:
            return cap
        exp = node.exp
        if exp.is_number:
            eb = _digit_bound(exp, depth + 1)
            if eb > 4:  # the exponent's own bound has more than 4 digits
                return cap
            try:
                ev = exp.doit()
                if ev.is_Integer:
                    mag = abs(int(ev))
                else:
                    mag = max(1, int(math.ceil(abs(float(ev)))))
            except Exception:  # noqa: BLE001
                return cap
            return min(cap, max(db, mag * db))
        # symbolic exponent: bounded so ordinary expressions like x^y still parse
        return min(cap, db * 1000 + _digit_bound(exp, depth + 1))
    if isinstance(node, sympy.factorial):
        arg = node.args[0]
        nb = _digit_bound(arg, depth + 1)
        if nb > 4:
            return cap
        try:
            n = float(arg.doit())
        except Exception:  # noqa: BLE001
            return cap
        if n < 2:
            return 1
        return min(cap, int(math.ceil(n * math.log10(n))) + 1)
    if isinstance(node, sympy.binomial):
        arg = node.args[0]
        nb = _digit_bound(arg, depth + 1)
        if nb > 4:
            return cap
        try:
            n = abs(float(arg.doit()))
        except Exception:  # noqa: BLE001
            return cap
        return min(cap, int(math.ceil(n * math.log10(2))) + 1)
    # unknown node type: fall back to the sum of its children's bounds
    children = getattr(node, "args", ())
    if not children:
        return 1
    return min(cap, sum(_digit_bound(a, depth + 1) for a in children))


def _too_large(tree: Any) -> bool:
    """True when the fast checks fail or the digit bound of any subtree exceeds the cap."""
    if _fast_too_large(tree):
        return True
    return _digit_bound(tree) > MAX_RESULT_DIGITS


def parse_expr_checked(text: str, transformations: tuple) -> tuple[Any | None, str | None]:
    """Parse ``text`` safely and return ``(expr, status)``.

    status is None on success, "too_large" when the expression is refused by the
    size guard, or "invalid" when the text is rejected or cannot be parsed.
    Never raises.
    """
    global _GLOBAL_DICT, _CHECK_DICT
    cleaned = clean_expression(text)
    if cleaned is None:
        return None, "invalid"
    if _GLOBAL_DICT is None:
        _GLOBAL_DICT = _sympy_namespace()
    if _CHECK_DICT is None:
        _CHECK_DICT = _check_namespace()
    from sympy.parsing.sympy_parser import parse_expr

    try:
        tree = parse_expr(
            cleaned,
            local_dict={},
            global_dict=dict(_CHECK_DICT),
            transformations=transformations,
            evaluate=False,
        )
    except Exception:  # noqa: BLE001
        return None, "invalid"
    if _too_large(tree):
        return None, "too_large"
    try:
        return (
            parse_expr(
                cleaned,
                local_dict={},
                global_dict=dict(_GLOBAL_DICT),
                transformations=transformations,
            ),
            None,
        )
    except Exception:  # noqa: BLE001
        return None, "invalid"


def safe_parse_expr(text: str, transformations: tuple) -> Any | None:
    """Parse ``text`` with SymPy under the allowlist and an empty builtins dict.

    Returns the parsed SymPy expression, or None if the text is rejected, refused
    by the size guard ("too large") or cannot be parsed. Never raises.
    """
    expr, _status = parse_expr_checked(text, transformations)
    return expr
