#!/usr/bin/env python3
"""Repeatable micro-benchmark suite for cg-cot hot paths.

Measures median and spread (min / max / IQR) across multiple runs for:
  1. execute_code (sandbox subprocess execution of standard Python snippets)
  2. compare_nl_and_code (NL vs code output cross-checking)
  3. evaluator (extract_answer + check_answer across GSM8K, MATH, FOLIO)
  4. analysis (matched-problem filtering + paired bootstrap_ci)
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import bootstrap_ci
from src.code_engine import compare_nl_and_code, execute_code
from src.evaluator import check_answer, extract_answer
from src.models import BenchmarkName, CodeResult


def _bench(fn, runs: int = 7, warmup: int = 1) -> dict:
    for _ in range(warmup):
        fn()
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    med = statistics.median(times_ms)
    q1 = statistics.quantiles(times_ms, n=4)[0] if len(times_ms) >= 4 else times_ms[0]
    q3 = statistics.quantiles(times_ms, n=4)[2] if len(times_ms) >= 4 else times_ms[-1]
    return {
        "runs": runs,
        "median_ms": round(med, 3),
        "min_ms": round(times_ms[0], 3),
        "max_ms": round(times_ms[-1], 3),
        "iqr_ms": round(q3 - q1, 3),
    }


# ── Workload 1: Sandbox code execution ──────────────────────────────

SNIPPETS = [
    "print(12 * 15 + 7)",
    "total = sum(range(1, 21))\nprint(total)",
    "print(round(math.sqrt(144) + 3.5, 2))",
    "a, b = 48, 18\nprint(math.gcd(a, b))",
    "print(True and not False)",
]


def bench_execute_code():
    for code in SNIPPETS:
        res = execute_code(code, timeout=5)
        assert res.executed, f"Snippet failed: {res.stderr}"


# ── Workload 2: NL-vs-code comparison ───────────────────────────────

COMPARE_CASES = [
    item
    for i in range(1, 21)
    for item in [
        (str(i * 2), str(i * 2)),
        (f"{i}.0", f"{i}.0000001"),
        ("True", "yes"),
        ("False", "no"),
        ("Uncertain", "unknown"),
        (f"The final answer is {i * 7}", str(i * 7)),
        (f"{i} apples", f"{i + 1} oranges"),
        (f"The total profit is ${i * 10}", f"The total profit is ${i * 10 + 5}"),
        (f"{i}/2", str(i / 2)),
        (f"{i}*x + x", f"{i + 1}*x"),
    ]
]  # 200 distinct comparisons per run


def bench_compare_nl_and_code():
    from src.code_engine import _try_sympy_eq
    if hasattr(_try_sympy_eq, "cache_clear"):
        _try_sympy_eq.cache_clear()
    for i, (nl, out) in enumerate(COMPARE_CASES):
        cr = CodeResult(executed=True, stdout=out)
        compare_nl_and_code(nl, cr)


# ── Workload 3: Answer extraction & checking ────────────────────────

EVAL_CASES = [
    ("Step 1: 4*5=20. #### 20", "20", BenchmarkName.GSM8K),
    ("We compute 1,234 + 56 = 1,290. Final Answer: 1,290", "1290", BenchmarkName.GSM8K),
    (r"Therefore the answer is \boxed{\frac{3}{4}}.", r"\dfrac{3}{4}", BenchmarkName.MATH),
    (r"Simplifying gives \boxed{\$12.50}.", "12.5", BenchmarkName.MATH),
    (r"Thus \boxed{\text{42}\%}.", "42", BenchmarkName.MATH),
    ("Based on the premises, the conclusion is False.", "False", BenchmarkName.FOLIO),
    ("We cannot determine this, so Unknown.", "Unknown", BenchmarkName.FOLIO),
] * 100  # 700 extract+check pairs per run


def bench_evaluator():
    for raw, gt, bench in EVAL_CASES:
        pred = extract_answer(raw, bench)
        check_answer(pred, gt, bench)


# ── Workload 4: Analysis (bootstrap_ci) ─────────────────────────────

_RNG = np.random.default_rng(0)
_A = _RNG.integers(0, 2, size=500).astype(float)
_B = _RNG.integers(0, 2, size=500).astype(float)


def bench_bootstrap_ci():
    bootstrap_ci(_A, _B, n_boot=2000)


def main():
    print("cg-cot benchmark suite")
    print("=" * 72)
    suites = [
        ("execute_code (5 snippets)", bench_execute_code, 5, 1),
        ("compare_nl_and_code (200 calls)", bench_compare_nl_and_code, 7, 1),
        ("evaluator extract+check (700 calls)", bench_evaluator, 7, 1),
        ("analysis.bootstrap_ci (n=500, B=2000)", bench_bootstrap_ci, 7, 1),
    ]
    for name, fn, runs, warmup in suites:
        stats = _bench(fn, runs=runs, warmup=warmup)
        print(
            f"{name:40s} | runs={stats['runs']} | "
            f"median={stats['median_ms']:8.3f} ms | "
            f"min={stats['min_ms']:8.3f} | max={stats['max_ms']:8.3f} | "
            f"IQR={stats['iqr_ms']:7.3f}"
        )


if __name__ == "__main__":
    main()
