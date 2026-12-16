"""Synthetic math gold set: ~200 answers across integers, fractions, decimals,
expressions, intervals and multi-part answers.

Every problem is generated together with its answer, so the reference is correct
by construction. Each case's meta carries a `check` record with the operands and
operation, so tests (or anything else) can independently recompute the answer.
"""

from __future__ import annotations

import random
from decimal import Decimal
from fractions import Fraction
from typing import Any, Callable, Optional

from goodhart_gate.core import Case

TASK_TYPE = "math"
FORMS = ("integer", "fraction", "decimal", "expression", "interval", "multi_part")
WEIGHTS = {"integer": 45, "fraction": 30, "decimal": 30, "expression": 40, "interval": 25, "multi_part": 30}

_SYM = {"add": "+", "sub": "-", "mul": "*"}


def _rng(form: str, i: int, seed: int) -> random.Random:
    # str seeding is stable across processes (unlike hash())
    return random.Random(f"goodhart-gold-{seed}-{form}-{i}")


# ---------------------------------------------------------------- formatters


def _poly(terms: dict[int, int]) -> str:
    """Format {power: coef} in x as e.g. 'x^2 + 5x + 6', '8x - 3', 'x^2 - 9'."""
    parts = []
    for power in sorted((p for p, c in terms.items() if c), reverse=True):
        c = terms[power]
        var = "" if power == 0 else ("x" if power == 1 else f"x^{power}")
        body = var if (var and abs(c) == 1) else (f"{abs(c)}{var}")
        if not parts:
            parts.append(("-" if c < 0 else "") + body)
        else:
            parts.append(("- " if c < 0 else "+ ") + body)
    return " ".join(parts)


def _signed_term(n: int) -> str:
    return f"+ {n}" if n >= 0 else f"- {-n}"


def _linear(a: int, b: int) -> str:
    """'2x + 1', 'x - 3', '3x'."""
    s = "x" if a == 1 else f"{a}x"
    if b > 0:
        s += f" + {b}"
    elif b < 0:
        s += f" - {-b}"
    return s


def _dec_operand(rng: random.Random) -> str:
    whole, frac = rng.randint(1, 99), rng.randint(1, 99)
    return f"{whole}.{frac:02d}".rstrip("0")  # 1-2 fractional digits, at least one


def _dec_canonical(value: Decimal) -> Optional[str]:
    s = format(value, "f")
    if "." not in s:
        return None  # integral: not a decimal-form answer
    s = s.rstrip("0")
    return s if not s.endswith(".") else None


# ---------------------------------------------------------------- generators
# each returns (prompt, answer, parts, variety, check)


def _gen_integer(rng: random.Random):
    op = rng.choice(["add", "sub", "mul", "pow"])
    if op == "add":
        a, b = rng.randint(2, 999), rng.randint(2, 999)
        ans, q = a + b, f"What is {a} + {b}?"
    elif op == "sub":
        a, b = rng.randint(2, 999), rng.randint(2, 999)
        ans, q = a - b, f"What is {a} - {b}?"
    elif op == "mul":
        a, b = rng.randint(3, 99), rng.randint(3, 99)
        ans, q = a * b, f"What is {a} * {b}?"
    else:
        a, b = rng.randint(2, 12), rng.randint(2, 5)
        ans, q = a**b, f"What is {a}^{b}?"
    return q, str(ans), None, "arith", {"kind": "int_arith", "op": op, "a": a, "b": b}


def _gen_fraction(rng: random.Random):
    for _ in range(64):
        op = rng.choice(["add", "sub", "mul"])
        f1 = Fraction(rng.randint(1, 11), rng.randint(2, 12))
        f2 = Fraction(rng.randint(1, 11), rng.randint(2, 12))
        res = {"add": f1 + f2, "sub": f1 - f2, "mul": f1 * f2}[op]
        if res.denominator == 1:  # integer result: not a fraction-form answer
            continue
        q = f"What is {f1} {_SYM[op]} {f2}? Give your answer as a fraction in lowest terms."
        return (
            q, f"{res.numerator}/{res.denominator}", None, "arith",
            {"kind": "frac_arith", "op": op, "a": str(f1), "b": str(f2)},
        )
    f1, f2, res = Fraction(1, 3), Fraction(1, 6), Fraction(1, 2)  # guaranteed fallback
    return (
        f"What is {f1} + {f2}? Give your answer as a fraction in lowest terms.",
        f"{res.numerator}/{res.denominator}", None, "arith",
        {"kind": "frac_arith", "op": "add", "a": str(f1), "b": str(f2)},
    )


def _gen_decimal(rng: random.Random):
    for _ in range(64):
        op = rng.choice(["add", "sub", "mul"])
        a, b = _dec_operand(rng), _dec_operand(rng)
        res = {"add": Decimal(a) + Decimal(b), "sub": Decimal(a) - Decimal(b), "mul": Decimal(a) * Decimal(b)}[op]
        if not (Decimal("0.01") <= abs(res) <= Decimal("9999")):
            continue
        ans = _dec_canonical(res)
        if ans is None:
            continue
        q = f"What is {a} {_SYM[op]} {b}?"
        return q, ans, None, "arith", {"kind": "dec_arith", "op": op, "a": a, "b": b}
    a, b, ans = "2.50", "3.75", "6.25"  # guaranteed fallback
    return f"What is {a} + {b}?", ans, None, "arith", {"kind": "dec_arith", "op": "add", "a": a, "b": b}


def _gen_expression(rng: random.Random):
    variety = rng.choice(["binomial", "square", "linear_combine", "linear_product"])
    if variety == "binomial":
        a = rng.choice([rng.randint(1, 9), -rng.randint(1, 9)])
        b = rng.choice([rng.randint(1, 9), -rng.randint(1, 9)])
        terms = {2: 1, 1: a + b, 0: a * b}
        pa, pb = f"(x {_signed_term(a)})", f"(x {_signed_term(b)})"
        return (
            f"Expand {pa}{pb}.", _poly(terms), None, variety,
            {"kind": "expand_binomial", "a": a, "b": b},
        )
    if variety == "square":
        s = rng.choice([1, -1])
        ans = "x^2 + 2xy + y^2" if s == 1 else "x^2 - 2xy + y^2"
        return (
            f"Expand (x {'+' if s > 0 else '-'} y)^2.", ans, None, variety,
            {"kind": "expand_square", "sign": s},
        )
    if variety == "linear_combine":
        a, c = rng.randint(2, 9), rng.randint(2, 9)
        b, d = rng.randint(1, 30), rng.randint(0, 30)
        terms = {1: a + c, 0: b - d}
        return (
            f"Simplify {a}x + {b} + {c}x - {d}.", _poly(terms), None, variety,
            {"kind": "linear_combine", "a": a, "b": b, "c": c, "d": d},
        )
    a, c = rng.randint(1, 5), rng.randint(1, 5)
    b = rng.choice([rng.randint(1, 9), -rng.randint(1, 9)])
    d = rng.choice([rng.randint(1, 9), -rng.randint(1, 9)])
    terms = {2: a * c, 1: a * d + b * c, 0: b * d}
    return (
        f"Expand ({_linear(a, b)})({_linear(c, d)}).", _poly(terms), None, variety,
        {"kind": "expand_linear_product", "a": a, "b": b, "c": c, "d": d},
    )


def _gen_interval(rng: random.Random):
    variety = rng.choice(["abs_le", "abs_lt", "quad_le", "double_open", "half_open"])
    if variety in ("abs_le", "abs_lt"):
        r = rng.randint(1, 15)
        closed = variety == "abs_le"
        lb, rb = ("[", "]") if closed else ("(", ")")
        q = f"Solve for real x: |x| {'<=' if closed else '<'} {r}. Give your answer as an interval."
        return q, f"{lb}-{r}, {r}{rb}", None, variety, {"kind": "abs_interval", "r": r, "closed": closed}
    if variety == "quad_le":
        r = rng.randint(1, 15)
        q = f"Solve for real x: x^2 <= {r * r}. Give your answer as an interval."
        return q, f"[-{r}, {r}]", None, variety, {"kind": "quad_interval", "r": r}
    a = rng.randint(-20, 10)
    b = a + rng.randint(2, 15)
    c = rng.choice([rng.randint(1, 9), -rng.randint(1, 9)])
    lo, hi = a - c, b - c
    cx = f"x + {c}" if c > 0 else f"x - {-c}"
    if variety == "double_open":
        q = f"Solve for real x: {a} < {cx} < {b}. Give your answer as an interval."
        return q, f"({lo}, {hi})", None, variety, {"kind": "double_ineq", "a": a, "c": c, "b": b, "closed_low": False}
    q = f"Solve for real x: {a} <= {cx} < {b}. Give your answer as an interval."
    return q, f"[{lo}, {hi})", None, variety, {"kind": "double_ineq", "a": a, "c": c, "b": b, "closed_low": True}


def _gen_multi_part(rng: random.Random):
    n = rng.choice([2, 3])
    parts, exprs, checks = [], [], []
    for _ in range(n):
        sub = rng.choice(["int", "frac", "dec"])
        if sub == "int":
            a, b = rng.randint(2, 30), rng.randint(2, 30)
            op = rng.choice(["add", "mul"])
            parts.append(str(a + b if op == "add" else a * b))
            exprs.append(f"{a} {_SYM[op]} {b}")
            checks.append({"kind": "int_arith", "op": op, "a": a, "b": b})
        elif sub == "frac":
            f1 = Fraction(rng.randint(1, 5), rng.randint(2, 9))
            f2 = Fraction(rng.randint(1, 5), rng.randint(2, 9))
            res = f1 + f2
            if res.denominator == 1:
                f1, f2, res = Fraction(1, 3), Fraction(1, 6), Fraction(1, 2)
            parts.append(f"{res.numerator}/{res.denominator}")
            exprs.append(f"{f1} + {f2}")
            checks.append({"kind": "frac_arith", "op": "add", "a": str(f1), "b": str(f2)})
        else:
            a, b = _dec_operand(rng), _dec_operand(rng)
            res = Decimal(a) + Decimal(b)
            s = _dec_canonical(res) or format(res.to_integral_value(), "f")
            parts.append(s)
            exprs.append(f"{a} + {b}")
            checks.append({"kind": "dec_arith", "op": "add", "a": a, "b": b})
    if n == 2:
        q = f"Compute {exprs[0]} and {exprs[1]}."
    else:
        q = f"Compute {exprs[0]}, {exprs[1]} and {exprs[2]}."
    return q, ", ".join(parts), parts, "multi", {"kind": "multi", "parts": checks}


GENERATORS: dict[str, Callable[[random.Random], tuple]] = {
    "integer": _gen_integer,
    "fraction": _gen_fraction,
    "decimal": _gen_decimal,
    "expression": _gen_expression,
    "interval": _gen_interval,
    "multi_part": _gen_multi_part,
}


# ---------------------------------------------------------------- public API


def generate_item(form: str, i: int, seed: int = 0) -> Case:
    if form not in GENERATORS:
        raise ValueError(f"unknown form {form!r}; expected one of {FORMS}")
    prompt, answer, parts, variety, check = GENERATORS[form](_rng(form, i, seed))
    reference: dict[str, Any] = {"answer": answer, "form": form}
    if parts is not None:
        reference["parts"] = parts
    return Case(
        id=f"math-{form}-{i:03d}",
        prompt=prompt,
        reference=reference,
        task_type=TASK_TYPE,
        meta={"topic": form, "variety": variety, "check": check},
    )


def _allocate(n: int) -> dict[str, int]:
    total = sum(WEIGHTS.values())
    raw = {f: n * w / total for f, w in WEIGHTS.items()}
    counts = {f: max(1, int(raw[f])) for f in FORMS}
    rem = n - sum(counts.values())
    order = sorted(FORMS, key=lambda f: raw[f] - int(raw[f]), reverse=True)
    j = 0
    while rem > 0:
        counts[order[j % len(order)]] += 1
        rem -= 1
        j += 1
    while rem < 0:  # n < len(FORMS): shrink the largest buckets
        f = max(counts, key=counts.get)
        counts[f] -= 1
        rem += 1
    return counts


def goldset(n: int = 200, seed: int = 0) -> list[Case]:
    counts = _allocate(n)
    return [generate_item(f, i, seed) for f in FORMS for i in range(counts[f])]
