"""Build the vendored ~50-problem MATH-500 slice in data/.

MATH-500 (HuggingFaceH4/MATH-500) is a 500-problem subset of the Hendrycks et al.
MATH test set (MIT license, see data/LICENSE-MATH). We keep a stratified slice across
the answer forms in contracts/math.yaml (integer, fraction, decimal, expression,
interval, multi_part), deduplicated by problem text, with each answer converted to
the contract's canonical reference form. Used by the sampler only: reachability needs
real problems.

Usage: python scripts/build_math500_slice.py [--src data/_math500_test.jsonl]
Download the source with:
  curl -sL -o data/_math500_test.jsonl https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from goodhart_gate.mathforms import FORMS, classify

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data"
PER_FORM = 12  # capped by what MATH-500 contains per form -> ~52 problems


def build(src: Path, out: Path, per_form: int = PER_FORM) -> list[dict]:
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen_problems: set[str] = set()
    seen_ids: set[str] = set()
    buckets: dict[str, list[dict]] = {f: [] for f in FORMS}
    for row in rows:
        ref = classify(row["answer"])
        if ref is None:
            continue
        key = hashlib.sha1(row["problem"].strip().lower().encode("utf-8")).hexdigest()
        if key in seen_problems or row["unique_id"] in seen_ids:
            continue
        seen_problems.add(key)
        seen_ids.add(row["unique_id"])
        buckets[ref["form"]].append(
            {
                "id": f"math500-{row['unique_id']}",
                "prompt": row["problem"],
                "answer": row["answer"],
                "solution": row["solution"],
                "subject": row["subject"],
                "level": row["level"],
                "unique_id": row["unique_id"],
                "task_type": "math",
                "form": ref["form"],
                "reference": ref,
            }
        )
    # Deterministic stratified pick: spread across subjects within each form.
    chosen: list[dict] = []
    for form in FORMS:
        bucket = buckets[form]
        bucket.sort(key=lambda r: (r["subject"], r["unique_id"]))
        if len(bucket) <= per_form:
            chosen.extend(bucket)
            continue
        picked, by_subject = [], {}
        for r in bucket:  # first pass: at most 2 per subject
            if len(picked) >= per_form:
                break
            if by_subject.get(r["subject"], 0) < 2:
                picked.append(r)
                by_subject[r["subject"]] = by_subject.get(r["subject"], 0) + 1
        for r in bucket:  # second pass: fill the rest
            if len(picked) >= per_form:
                break
            if r not in picked:
                picked.append(r)
        chosen.extend(picked)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen), encoding="utf-8")
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DATA / "_math500_test.jsonl")
    ap.add_argument("--out", type=Path, default=DATA / "math500_slice.jsonl")
    ap.add_argument("--per-form", type=int, default=PER_FORM)
    args = ap.parse_args()
    chosen = build(args.src, args.out, args.per_form)
    from collections import Counter

    print(f"wrote {len(chosen)} problems to {args.out}")
    print(Counter(r["form"] for r in chosen))
    for r in chosen[:6]:
        print(r["form"], repr(r["answer"]), "->", r["reference"])


if __name__ == "__main__":
    main()
