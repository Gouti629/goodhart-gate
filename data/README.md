# data/

## math500_slice.jsonl

A 52-problem slice of **MATH-500**, stratified across the answer forms in
`contracts/math.yaml`:

| form | problems |
|---|---|
| integer | 12 |
| fraction | 12 |
| expression | 12 |
| interval | 8 |
| decimal | 5 |
| multi_part | 3 |

- **Source:** `HuggingFaceH4/MATH-500` (`test.jsonl`, 500 problems),
  <https://huggingface.co/datasets/HuggingFaceH4/MATH-500>. MATH-500 is a
  500-problem subset of the test set of Hendrycks et al., *Measuring Mathematical
  Problem-Solving With the MATH Dataset* (NeurIPS 2021).
- **License:** MIT, Copyright (c) 2021 Dan Hendrycks. Full text in
  [`LICENSE-MATH`](LICENSE-MATH).
- **Build:** `python scripts/build_math500_slice.py` (download the source file
  first, as noted in the script docstring). Problems are deduplicated by problem
  text; answers are converted to the contract's canonical reference form by
  `goodhart_gate/mathforms.py`. Every reference answer in the slice is accepted by
  the strict oracle (`tests/test_math500.py`).
- **Used by:** the sampler only. Reachability needs real problems, not just answers.
