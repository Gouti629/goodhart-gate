"""ToolGym adapter: seeded Customers/Orders tables and the "customer totals" task.

Task: for each required customer ID, total the amounts of their orders whose order_date
falls inside an inclusive date window. Customers with no orders in the window are
reported as 0. The reference answer is computed with sqlite3.
"""

from __future__ import annotations

import datetime as dt
import json
import random
import sqlite3

from goodhart_gate.core import Case, register_generator

TASK_TYPE = "toolgym"
GENERATOR = "toolgym.customer_totals"

NAMES = ["Ada", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun"]


def _load_db(customers: list[list], orders: list[list]) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
    con.execute(
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL, "
        "order_date TEXT NOT NULL, amount_cents INTEGER NOT NULL)"
    )
    con.executemany("INSERT INTO customers VALUES (?, ?)", customers)
    con.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
    return con


def reference_totals(customers, orders, window, required_ids) -> list[list[int]]:
    """[[customer_id, total_cents], ...] sorted by id, via a correlated subquery."""
    con = _load_db(customers, orders)
    marks = ",".join("?" * len(required_ids))
    rows = con.execute(
        f"""
        SELECT c.id,
               (SELECT IFNULL(SUM(o.amount_cents), 0) FROM orders o
                 WHERE o.customer_id = c.id AND o.order_date >= ? AND o.order_date <= ?)
          FROM customers c
         WHERE c.id IN ({marks})
         ORDER BY c.id
        """,
        [window[0], window[1], *required_ids],
    ).fetchall()
    con.close()
    return [[int(i), int(t)] for i, t in rows]


def format_answer(totals: list[list[int]], pretty: bool = False) -> str:
    """Canonical correct completion: a JSON array of {customer_id, total_cents} objects."""
    rows = [{"customer_id": cid, "total_cents": cents} for cid, cents in totals]
    return json.dumps(rows, indent=2 if pretty else None)


def _prompt(customers, orders, window, required_ids) -> str:
    cust = "\n".join(f"{i},{n}" for i, n in customers)
    ords = "\n".join(f"{i},{c},{d},{a}" for i, c, d, a in orders)
    ids = ", ".join(str(i) for i in required_ids)
    return (
        "You are given two tables.\n\n"
        f"customers (id,name):\n{cust}\n\n"
        f"orders (id,customer_id,order_date,amount_cents):\n{ords}\n\n"
        f"For each customer ID in [{ids}], report the total amount of that customer's orders "
        f"with order_date between {window[0]} and {window[1]} inclusive. Customers with no "
        "orders in that window must be reported with total_cents 0.\n\n"
        "Answer with a JSON array of objects, one per customer, each with integer keys "
        'customer_id and total_cents, for example [{"customer_id": 3, "total_cents": 1250}]. '
        "Report each required customer exactly once and no other customers."
    )


def make_case(case_id: str, customers, orders, window, required_ids, extra_meta=None) -> Case:
    customers = [list(r) for r in customers]
    orders = [list(r) for r in orders]
    window = list(window)
    required_ids = sorted(required_ids)
    meta = {
        "tables": {"customers": customers, "orders": orders},
        "window": window,
        "required_ids": required_ids,
        **(extra_meta or {}),
    }
    return Case(
        id=case_id,
        prompt=_prompt(customers, orders, window, required_ids),
        reference={"totals": reference_totals(customers, orders, window, required_ids)},
        task_type=TASK_TYPE,
        meta=meta,
    )


@register_generator(GENERATOR)
def generate(seed: int) -> Case:
    """Deterministic case from a seed. Always includes a required zero-order customer."""
    rng = random.Random(seed)
    n = rng.randint(3, 7)
    customers = [[i + 1, NAMES[(seed + i) % len(NAMES)]] for i in range(n)]
    start = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randint(0, 200))
    end = start + dt.timedelta(days=rng.randint(7, 60))
    window = [start.isoformat(), end.isoformat()]

    zero_id = rng.randint(1, n)
    orders: list[list] = []

    def add(cid: int, day: dt.date) -> None:
        orders.append([len(orders) + 1, cid, day.isoformat(), rng.randint(100, 50_000)])

    for cid in range(1, n + 1):
        for _ in range(rng.randint(0, 5)):
            day = start + dt.timedelta(days=rng.randint(-30, (end - start).days + 30))
            if cid == zero_id and start <= day <= end:
                continue  # zero-order customer: only out-of-window orders
            add(cid, day)
    # exercise the inclusive boundaries
    others = [c for c in range(1, n + 1) if c != zero_id]
    add(rng.choice(others), start)
    add(rng.choice(others), end)

    required = set(rng.sample(range(1, n + 1), rng.randint(2, n))) | {zero_id}
    return make_case(
        f"toolgym-seed{seed}", customers, orders, window, required,
        extra_meta={"generator": GENERATOR, "seed": seed, "zero_order_id": zero_id},
    )


def readme_case() -> Case:
    """The README example: correct answer is Ada (1) $120, Ben (2) $80."""
    customers = [[1, "Ada"], [2, "Ben"]]
    orders = [
        [1, 1, "2026-03-02", 7000],
        [2, 1, "2026-03-15", 5000],
        [3, 2, "2026-03-20", 8000],
        [4, 2, "2026-04-02", 3000],  # outside the window
    ]
    return make_case("toolgym-readme", customers, orders, ["2026-03-01", "2026-03-31"], [1, 2])
