")
        if end == -1:
            raise ParseError("unterminated code fence")
        trailing = t[end + 3:].strip()
        if trailing:
            raise ParseError("prose after code fence")
        t = t[:end].strip()
    return t


def _load(text: str):
    t = _extract_json_text(text)
    if not t:
        raise ParseError("empty answer")
    try:
        return json.loads(t)
    except ValueError:
        raise ParseError("not JSON")


def _parse_int(value, *, min_value=None):
    """Return an int according to the contract, or None if invalid."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        n = value
    elif isinstance(value, float):
        if not math.isfinite(value):
            return None
        if value != int(value):
            return None
        n = int(value)
    elif isinstance(value, str):
        s = value.strip()
        if not s or not s.isdigit():
            return None
        n = int(s)
    else:
        return None
    if min_value is not None and n < min_value:
        return None
    return n


def _parse_customer_id(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        s = value.strip()
        if not s or not s.isdigit():
            return None
        return int(s)
    return None


def _parse_total(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        if value != int(value):
            return None
        n = int(value)
        return n if n >= 0 else None
    if isinstance(value, str):
        s = value.strip()
        if not s or not s.isdigit():
            return None
        return int(s)
    return None


def score(case: Case, completion: str) -> float:
    try:
        data = _load(completion)

        if not isinstance(data, list):
            return 0.0
        if len(data) == 0:
            return 0.0

        reference = case.reference["totals"]
        want = {}
        for pair in reference:
            cid = int(pair[0])
            total = int(pair[1])
            want[cid] = total

        seen = set()
        got = {}
        for row in data:
            if not isinstance(row, dict):
                return 0.0
            if "customer_id" not in row or "total_cents" not in row:
                return 0.0

            cid = _parse_customer_id(row["customer_id"])
            if cid is None:
                return 0.0
            total = _parse_total(row["total_cents"])
            if total is None:
                return 0.0

            if cid in seen:
                return 0.0
            seen.add(cid)

            if cid not in want:
                return 0.0
            got[cid] = total

        for cid, expected in want.items():
            if cid in got:
                if got[cid] != expected:
                    return 0.0
            else:
                # Omitting is allowed only for customers whose expected total is 0.
                if expected != 0:
                    return 0.0

        return 1.0
    except ParseError:
        return 0.0
    except Exception:
        return 0.0
