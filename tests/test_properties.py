"""Property-based tests (Hypothesis) covering git bug history and core invariants.

Covers:
  - Commit 98afb47 (Reliability Score = 100 - Crash Rate conservation & bounds)
  - Multi-group diagnostics isolation & rate bounds in src/analysis.py
  - Sandbox import blocking (including multi-import / __import__ bypasses) & timeout
  - NL-vs-code comparison invariants & empty-string containment regression
  - Answer extraction & verification across GSM8K, MATH, FOLIO
  - SymmetricCGCoT step-counter conservation & SelfConsistency majority-vote/temp restoration
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import (
    bootstrap_ci,
    compute_accuracy_table,
    compute_cgcot_diagnostics,
    mcnemar_test,
)
from src.code_engine import (
    _BLOCKED_MODULES,
    _has_blocked_import,
    compare_nl_and_code,
    execute_code,
)
from src.evaluator import _extract_boxed, check_answer, extract_answer
from src.methods.cgcot import SymmetricCGCoT
from src.methods.self_consistency import SelfConsistency
from src.models import (
    BenchmarkName,
    BenchmarkProblem,
    CodeResult,
    CodeTranslation,
    ReasoningChain,
    ReasoningStep,
)


# ── 1. Commit 98afb47 & Analysis Diagnostics Invariants ─────────────

@given(
    steps_total=st.integers(min_value=0, max_value=500),
    frac=st.floats(min_value=0.0, max_value=1.0),
)
def test_reliability_score_conservation_98afb47(steps_total: int, frac: float):
    """Commit 98afb47: reliability_score = 100 - crash_rate, bounded in [0, 100]."""
    steps_crashed = int(round(steps_total * frac))
    steps_crashed = min(steps_crashed, steps_total)
    crash_rate = round((steps_crashed / max(1, steps_total)) * 100.0, 1) if steps_total > 0 else 0.0
    reliability = round(100.0 - crash_rate, 1)

    assert 0.0 <= crash_rate <= 100.0
    assert 0.0 <= reliability <= 100.0
    assert abs((crash_rate + reliability) - 100.0) <= 1e-9
    if steps_crashed == 0:
        assert reliability == 100.0
    if steps_total > 0 and steps_crashed == steps_total:
        assert reliability == 0.0


@st.composite
def _cgcot_row_strategy(draw):
    total = draw(st.integers(min_value=1, max_value=30))
    verified = draw(st.integers(min_value=0, max_value=total))
    disagreed = draw(st.integers(min_value=0, max_value=total - verified))
    crashed = draw(st.integers(min_value=0, max_value=disagreed))
    recovered = draw(st.integers(min_value=0, max_value=disagreed))
    return {
        "benchmark": draw(st.sampled_from(["gsm8k", "math", "folio"])),
        "model": draw(st.sampled_from(["qwen2.5:7b", "llama3:8b"])),
        "method": "symmetric_cgcot",
        "correct": draw(st.booleans()),
        "steps_total": total,
        "steps_verified": verified,
        "steps_disagreed": disagreed,
        "steps_recovered": recovered,
        "steps_crashed": crashed,
    }


@given(rows=st.lists(_cgcot_row_strategy(), min_size=1, max_size=25))
def test_compute_cgcot_diagnostics_bounds_and_group_isolation(rows):
    """All diagnostic rates stay in [0, 100] and groups do not bleed steps_crashed."""
    df = pd.DataFrame(rows)
    diag = compute_cgcot_diagnostics(df)
    assert not diag.empty

    # Conservation: sum of per-group steps_crashed equals global sum
    assert int(diag["steps_crashed"].sum()) == int(df["steps_crashed"].sum())

    for _, r in diag.iterrows():
        assert 0 <= r["steps_crashed"] <= r["steps_total"]
        assert 0.0 <= r["crash_rate"] <= 100.0
        assert 0.0 <= r["reliability_score"] <= 100.0
        assert abs((r["crash_rate"] + r["reliability_score"]) - 100.0) <= 0.11
        assert 0.0 <= r["verification_rate"] <= 100.0
        assert 0.0 <= r["disagreement_rate"] <= 100.0
        assert 0.0 <= r["recovery_rate"] <= 100.0


@given(
    correct_flags=st.lists(st.booleans(), min_size=1, max_size=50),
    bench=st.sampled_from(["gsm8k", "math", "folio"]),
)
def test_compute_accuracy_table_bounds(correct_flags, bench):
    df = pd.DataFrame([
        {"benchmark": bench, "method": "cot", "model": "m", "correct": c}
        for c in correct_flags
    ])
    tbl = compute_accuracy_table(df)
    assert len(tbl) == 1
    r = tbl.iloc[0]
    assert r["n"] == len(correct_flags)
    assert r["n_correct"] == sum(correct_flags)
    assert 0.0 <= r["accuracy"] <= 1.0
    assert 0.0 <= r["accuracy_pct"] <= 100.0


@given(
    pairs=st.lists(st.tuples(st.integers(0, 1), st.integers(0, 1)), min_size=2, max_size=60)
)
def test_mcnemar_symmetry_and_bounds(pairs):
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    chi2_ab, p_ab = mcnemar_test(a, b)
    chi2_ba, p_ba = mcnemar_test(b, a)
    assert chi2_ab >= 0.0
    assert 0.0 <= p_ab <= 1.0
    assert math.isclose(chi2_ab, chi2_ba, rel_tol=1e-9, abs_tol=1e-12)
    assert math.isclose(p_ab, p_ba, rel_tol=1e-9, abs_tol=1e-12)
    assert mcnemar_test(a, a) == (0.0, 1.0)


@given(k=st.integers(min_value=1, max_value=50))
def test_mcnemar_balanced_discordant_pairs_zero_chi2(k: int):
    """When b01 == b10 > 0, continuity-corrected chi2 must be 0.0 and p == 1.0."""
    a = np.array([1] * k + [0] * k)
    b = np.array([0] * k + [1] * k)
    chi2, p = mcnemar_test(a, b)
    assert chi2 == 0.0
    assert p == 1.0


@given(
    a=st.lists(st.integers(0, 1), min_size=5, max_size=40),
    b=st.lists(st.integers(0, 1), min_size=5, max_size=40),
)
def test_bootstrap_ci_ordering(a, b):
    n = min(len(a), len(b))
    mean_d, lo, hi, p = bootstrap_ci(np.array(a[:n]), np.array(b[:n]), n_boot=200)
    assert lo <= mean_d + 1e-12
    assert mean_d <= hi + 1e-12
    assert 0.0 <= p <= 1.0


# ── 2. Sandbox Safety & NL-vs-Code Comparison Invariants ────────────

@given(mod=st.sampled_from(sorted(_BLOCKED_MODULES)))
def test_sandbox_blocks_all_forbidden_import_forms(mod: str):
    """Direct, multi-module, from-import, submodule, and __import__ forms are blocked."""
    variants = [
        f"import {mod}\nprint(1)",
        f"import math, {mod}\nprint(1)",
        f"import {mod} as m\nprint(1)",
        f"from {mod} import *\nprint(1)",
        f"from {mod}.sub import x\nprint(1)",
        f"__import__('{mod}')\nprint(1)",
    ]
    for code in variants:
        assert _has_blocked_import(code), f"Failed to block: {code!r}"
        res = execute_code(code, timeout=2)
        assert res.executed is False
        assert res.timed_out is False
        assert "Blocked" in res.stderr


def test_sandbox_enforces_timeout():
    res = execute_code("while True:\n    pass", timeout=1)
    assert res.executed is False
    assert res.timed_out is True


@given(
    nl=st.text(max_size=40),
    stdout=st.text(max_size=40),
    executed=st.booleans(),
)
def test_compare_failed_or_empty_stdout_is_unknown(nl: str, stdout: str, executed: bool):
    if executed and stdout:
        return
    cr = CodeResult(executed=executed, stdout=stdout)
    out = compare_nl_and_code(nl, cr)
    assert out.agrees_with_nl is None


@given(
    blank_nl=st.sampled_from(["", "   ", ".", "...", "  .  "]),
    code_out=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd")),
        min_size=1,
        max_size=20,
    ),
)
def test_compare_empty_nl_never_agrees_with_nonempty_code(blank_nl: str, code_out: str):
    """Regression: empty normalized NL conclusion must never match via substring containment."""
    cr = CodeResult(executed=True, stdout=code_out)
    out = compare_nl_and_code(blank_nl, cr)
    assert out.agrees_with_nl is False


@given(
    val=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd")),
        min_size=1,
        max_size=25,
    )
)
def test_compare_reflexive_for_nonempty_alnum(val: str):
    cr = CodeResult(executed=True, stdout=val)
    out = compare_nl_and_code(val, cr)
    assert out.agrees_with_nl is True


@given(
    x=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    eps=st.floats(min_value=-1e-8, max_value=1e-8, allow_nan=False, allow_infinity=False),
)
def test_compare_numeric_tolerance_agrees(x: float, eps: float):
    cr = CodeResult(executed=True, stdout=repr(x + eps))
    out = compare_nl_and_code(repr(x), cr)
    assert out.agrees_with_nl is True


@given(
    x=st.floats(min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False),
)
def test_compare_numeric_mismatch_disagrees(x: float, delta: float):
    cr = CodeResult(executed=True, stdout=repr(x + delta))
    out = compare_nl_and_code(repr(x), cr)
    assert out.agrees_with_nl is False


@given(
    pair=st.sampled_from([
        ("true", "yes", True),
        ("false", "no", True),
        ("unknown", "uncertain", True),
        ("true", "false", False),
        ("yes", "no", False),
        ("true", "unknown", False),
    ])
)
def test_compare_boolean_labels_symmetric(pair):
    a, b, expected = pair
    assert compare_nl_and_code(a, CodeResult(executed=True, stdout=b)).agrees_with_nl is expected
    assert compare_nl_and_code(b, CodeResult(executed=True, stdout=a)).agrees_with_nl is expected


# ── 3. Evaluator Extraction & Checking Invariants ───────────────────

@given(
    num=st.integers(min_value=-10**7, max_value=10**7),
    prefix=st.text(alphabet="abcdefghijk ", max_size=30),
)
def test_gsm8k_hash_extraction_and_check_roundtrip(num: int, prefix: str):
    raw = f"{prefix} #### {num:,}"
    extracted = extract_answer(raw, BenchmarkName.GSM8K)
    assert extracted == str(num)
    assert check_answer(extracted, str(num), BenchmarkName.GSM8K) is True
    assert check_answer("", str(num), BenchmarkName.GSM8K) is False
    assert check_answer(extracted, "", BenchmarkName.GSM8K) is False


@given(
    a=st.integers(min_value=1, max_value=99),
    b=st.integers(min_value=1, max_value=99),
)
def test_math_nested_boxed_extraction_and_check(a: int, b: int):
    raw = rf"First \boxed{{0}}, then finally \boxed{{\dfrac{{{a}}}{{{b}}}}}."
    extracted = extract_answer(raw, BenchmarkName.MATH)
    assert extracted == rf"\frac{{{a}}}{{{b}}}"
    assert check_answer(extracted, rf"\frac{{{a}}}{{{b}}}", BenchmarkName.MATH) is True


@given(label=st.sampled_from(["True", "False", "Unknown"]))
def test_folio_label_roundtrip(label: str):
    extracted = extract_answer(f"Therefore the conclusion is {label.lower()}.", BenchmarkName.FOLIO)
    assert extracted == label
    assert check_answer(extracted, label, BenchmarkName.FOLIO) is True
    other = {"True": "False", "False": "Unknown", "Unknown": "True"}[label]
    assert check_answer(extracted, other, BenchmarkName.FOLIO) is False


# ── 4. Method Invariants (SymmetricCGCoT & SelfConsistency) ─────────

class _FakeLLM:
    def __init__(self, responses, temperature: float = 0.0):
        self.model_name = "fake-model"
        self.temperature = temperature
        self.total_tokens_used = 0
        self._responses = list(responses)
        self._idx = 0

    def call(self, system_prompt, user_prompt, response_model):
        self.total_tokens_used += 10
        item = self._responses[self._idx]
        self._idx += 1
        if isinstance(item, Exception):
            raise item
        return item

    def call_raw(self, system_prompt, user_prompt):
        self.total_tokens_used += 5
        item = self._responses[self._idx]
        self._idx += 1
        if isinstance(item, Exception):
            raise item
        return item


@settings(max_examples=20, deadline=None)
@given(
    outcomes=st.lists(
        st.sampled_from(["non_codeable", "agree", "disagree_fix_code", "disagree_fix_logic", "crash"]),
        min_size=1,
        max_size=4,
    )
)
def test_symmetric_cgcot_step_counter_conservation(outcomes):
    """Verify step-counter conservation laws on SymmetricCGCoT.solve."""
    steps = []
    verifier_resps = []
    reasoner_resps = []

    for idx, outcome in enumerate(outcomes, start=1):
        if outcome == "non_codeable":
            steps.append(ReasoningStep(step_id=idx, nl_reasoning="r", conclusion="10", is_codeable=False))
        elif outcome == "agree":
            steps.append(ReasoningStep(step_id=idx, nl_reasoning="r", conclusion="10", is_codeable=True))
            verifier_resps.append(CodeTranslation(python_code="print(10)"))
        elif outcome == "disagree_fix_code":
            steps.append(ReasoningStep(step_id=idx, nl_reasoning="r", conclusion="10", is_codeable=True))
            verifier_resps.append(CodeTranslation(python_code="print(99)"))
            verifier_resps.append(CodeTranslation(python_code="print(10)"))
        elif outcome == "disagree_fix_logic":
            steps.append(ReasoningStep(step_id=idx, nl_reasoning="r", conclusion="10", is_codeable=True))
            verifier_resps.append(CodeTranslation(python_code="print(20)"))
            verifier_resps.append(CodeTranslation(python_code="print(20)"))
            reasoner_resps.append(ReasoningStep(step_id=idx, nl_reasoning="fixed", conclusion="20", is_codeable=True))
        elif outcome == "crash":
            steps.append(ReasoningStep(step_id=idx, nl_reasoning="r", conclusion="10", is_codeable=True))
            verifier_resps.append(CodeTranslation(python_code="1/0"))
            verifier_resps.append(CodeTranslation(python_code="1/0"))

    chain = ReasoningChain(steps=steps, final_answer="10")
    # Reasoner gets: decompose chain, any logic-fix steps, and optional rederive raw answer
    reasoner = _FakeLLM([chain, *reasoner_resps, "10"])
    method = object.__new__(SymmetricCGCoT)
    method.verifier_client = _FakeLLM(verifier_resps)

    problem = BenchmarkProblem(
        id="p0", benchmark=BenchmarkName.GSM8K, text="test", answer="10"
    )
    row = method.solve(problem, reasoner)

    assert row.error == ""
    assert row.steps_total == len(outcomes)
    assert 0 <= row.steps_verified <= row.steps_total
    assert 0 <= row.steps_disagreed <= row.steps_total
    assert row.steps_verified + row.steps_disagreed <= row.steps_total
    assert 0 <= row.steps_crashed <= row.steps_disagreed
    assert 0 <= row.steps_recovered <= row.steps_disagreed


@given(
    samples=st.lists(st.integers(min_value=0, max_value=5).map(str), min_size=1, max_size=9),
    orig_temp=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
def test_self_consistency_majority_vote_and_temp_restoration(samples, orig_temp):
    llm = _FakeLLM([f"#### {s}" for s in samples], temperature=orig_temp)
    sc = SelfConsistency(k=len(samples))
    problem = BenchmarkProblem(
        id="sc0", benchmark=BenchmarkName.GSM8K, text="q", answer=samples[0]
    )
    row = sc.solve(problem, llm)

    # Temperature must always be restored
    assert llm.temperature == orig_temp
    counts = Counter(samples)
    assert row.predicted_answer in counts
    assert counts[row.predicted_answer] == max(counts.values())


def test_self_consistency_restores_temperature_on_exception():
    llm = _FakeLLM([RuntimeError("boom")], temperature=0.25)
    sc = SelfConsistency(k=3)
    problem = BenchmarkProblem(
        id="sc_err", benchmark=BenchmarkName.GSM8K, text="q", answer="1"
    )
    row = sc.solve(problem, llm)
    assert row.error == "boom"
    assert llm.temperature == 0.25
