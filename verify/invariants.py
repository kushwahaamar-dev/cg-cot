#!/usr/bin/env python3
"""Formal verification of cg-cot core invariants using Z3.

Verifies:
  1. NL-vs-code agreement/disagreement 3-valued logic & numeric tolerance
  2. Self-Consistency majority-vote properties (optimality, pigeonhole, strict majority)
  3. Code-sandbox safety (blocked imports) & timeout enforcement state machine
  4. SymmetricCGCoT inductive step-counter conservation laws
  5. Reliability Score / Crash Rate conservation (commit 98afb47) & diagnostic rate bounds
  6. Accuracy bounds & McNemar continuity-corrected symmetry / balanced-pair soundness

Also demonstrates concrete Z3 counterexamples for 4 pre-fix bugs in HEAD that were
fixed during the overhaul.
"""

from __future__ import annotations

import sys
from z3 import (
    And,
    Bool,
    If,
    Implies,
    Int,
    Not,
    Or,
    Real,
    Solver,
    ToReal,
    sat,
    unsat,
)


def _prove(name: str, constraints: list, prop) -> None:
    """Prove that `constraints ==> prop` by checking `constraints ∧ ¬prop` is UNSAT."""
    s = Solver()
    s.add(*constraints)
    s.add(Not(prop))
    res = s.check()
    if res != unsat:
        model = s.model() if res == sat else None
        raise AssertionError(f"FAILED to prove '{name}' (result={res}, model={model})")
    print(f"  [PROVED]         {name}")


def _expect_counterexample(name: str, constraints: list, prop) -> None:
    """Confirm a pre-fix buggy formula admits a concrete SAT counterexample."""
    s = Solver()
    s.add(*constraints)
    s.add(Not(prop))
    res = s.check()
    if res != sat:
        raise AssertionError(f"Expected counterexample for '{name}', got {res}")
    print(f"  [COUNTEREXAMPLE] {name} -> {s.model()}")


def _z3_abs(x):
    return If(x >= 0, x, -x)


def _z3_max(a, b):
    return If(a >= b, a, b)


# ── 1. Agreement / Disagreement Logic (src/code_engine.py) ──────────

def verify_compare_nl_and_code() -> None:
    print("1. NL-vs-code agreement/disagreement logic (compare_nl_and_code)")
    UNKNOWN, FALSE, TRUE = 0, 1, 2

    executed = Bool("executed")
    has_stdout = Bool("has_stdout")
    nl_nonempty = Bool("nl_nonempty")
    code_nonempty = Bool("code_nonempty")
    exact_eq = Bool("exact_eq")
    both_num = Bool("both_num")
    num_close = Bool("num_close")
    both_bool = Bool("both_bool")
    bool_eq = Bool("bool_eq")
    sympy_known = Bool("sympy_known")
    sympy_eq = Bool("sympy_eq")
    contains = Bool("contains")

    # Pre-fix bug: `nl_norm in code_norm` is always True when nl_norm == ""
    buggy_contains = Or(Not(nl_nonempty), Not(code_nonempty), contains)
    buggy_agrees = If(
        Or(Not(executed), Not(has_stdout)),
        UNKNOWN,
        If(
            exact_eq,
            TRUE,
            If(
                both_num,
                If(num_close, TRUE, FALSE),
                If(
                    And(sympy_known, sympy_eq),
                    TRUE,
                    If(
                        both_bool,
                        If(bool_eq, TRUE, FALSE),
                        If(buggy_contains, TRUE, FALSE),
                    ),
                ),
            ),
        ),
    )
    _expect_counterexample(
        "pre-fix empty NL falsely agrees via substring containment",
        [
            executed,
            has_stdout,
            Not(nl_nonempty),
            code_nonempty,
            Not(exact_eq),
            Not(both_num),
            Not(both_bool),
            Not(sympy_known),
        ],
        buggy_agrees == FALSE,
    )

    # Post-fix model matching src/code_engine.py:compare_nl_and_code
    agrees = If(
        Or(Not(executed), Not(has_stdout)),
        UNKNOWN,
        If(
            And(nl_nonempty, exact_eq),
            TRUE,
            If(
                both_num,
                If(num_close, TRUE, FALSE),
                If(
                    both_bool,
                    If(bool_eq, TRUE, FALSE),
                    If(
                        sympy_known,
                        If(sympy_eq, TRUE, FALSE),
                        If(And(nl_nonempty, code_nonempty, contains), TRUE, FALSE),
                    ),
                ),
            ),
        ),
    )

    _prove(
        "failed execution or empty stdout always yields UNKNOWN",
        [],
        Implies(Or(Not(executed), Not(has_stdout)), agrees == UNKNOWN),
    )
    _prove(
        "successful execution with stdout always yields TRUE or FALSE (never UNKNOWN)",
        [],
        Implies(And(executed, has_stdout), Or(agrees == TRUE, agrees == FALSE)),
    )
    _prove(
        "empty NL conclusion never agrees with non-empty non-numeric/non-bool code output",
        [
            executed,
            has_stdout,
            Not(nl_nonempty),
            code_nonempty,
            Not(both_num),
            Not(both_bool),
            Not(sympy_known),
        ],
        agrees == FALSE,
    )

    # Numeric tolerance soundness & symmetry in Real arithmetic
    nl_f, code_f = Real("nl_f"), Real("code_f")
    tol = Real("tol")
    num_agree_ab = _z3_abs(nl_f - code_f) < tol
    num_agree_ba = _z3_abs(code_f - nl_f) < tol
    _prove(
        "numeric comparison is reflexive and symmetric for tol > 0",
        [tol == 1e-6],
        And(
            Implies(nl_f == code_f, num_agree_ab),
            num_agree_ab == num_agree_ba,
        ),
    )


# ── 2. Self-Consistency Majority Vote (src/methods/self_consistency.py) ──

def verify_majority_vote() -> None:
    print("2. Self-Consistency majority-vote invariants")
    # Model m = 4 distinct candidate buckets with arbitrary total samples k >= 1
    m = 4
    k = Int("k")
    v = [Int(f"v_{i}") for i in range(m)]
    winner = Int("winner")

    # Winner is chosen with maximal vote count (matching Counter.most_common(1))
    win_count = Int("win_count")
    base = [
        k >= 1,
        *[vi >= 0 for vi in v],
        sum(v) == k,
        winner >= 0,
        winner < m,
        *[Implies(winner == i, win_count == v[i]) for i in range(m)],
        *[win_count >= vi for vi in v],
    ]

    _prove(
        "majority-vote winner meets pigeonhole lower bound (m * win_count >= k)",
        base,
        m * win_count >= k,
    )
    _prove(
        "unanimous samples always select the unanimous answer",
        base + [v[0] == k],
        And(winner == 0, win_count == k),
    )
    _prove(
        "strict majority (> k/2) uniquely determines the winner",
        base + [2 * v[1] > k],
        winner == 1,
    )


# ── 3. Sandbox Safety & Timeout Enforcement (src/code_engine.py) ────

def verify_sandbox_safety() -> None:
    print("3. Code-sandbox safety & timeout enforcement (execute_code)")
    has_blocked = Bool("has_blocked")
    timed_out_ev = Bool("timed_out_ev")
    rc_zero = Bool("rc_zero")
    other_exc = Bool("other_exc")

    # Exact transition model of execute_code()
    blocked_out = has_blocked
    subprocess_ran = Not(has_blocked)
    timed_out_out = And(subprocess_ran, timed_out_ev)
    executed_out = And(subprocess_ran, Not(timed_out_ev), Not(other_exc), rc_zero)

    _prove(
        "blocked import prevents subprocess launch and sets executed=False, timed_out=False",
        [],
        Implies(has_blocked, And(Not(subprocess_ran), Not(executed_out), Not(timed_out_out), blocked_out)),
    )
    _prove(
        "timeout always results in executed=False and timed_out=True",
        [],
        Implies(And(Not(has_blocked), timed_out_ev), And(Not(executed_out), timed_out_out)),
    )
    _prove(
        "executed, blocked, and timed_out are pairwise mutually exclusive",
        [],
        And(
            Not(And(executed_out, blocked_out)),
            Not(And(executed_out, timed_out_out)),
            Not(And(blocked_out, timed_out_out)),
        ),
    )
    _prove(
        "executed=True iff no blocked import, no timeout, no exception, and exit code 0",
        [],
        executed_out == And(Not(has_blocked), Not(timed_out_ev), Not(other_exc), rc_zero),
    )


# ── 4. SymmetricCGCoT Step-Counter Conservation (src/methods/cgcot.py) ──

def verify_cgcot_step_conservation() -> None:
    print("4. SymmetricCGCoT inductive step-counter conservation")

    def inv(tot, ver, dis, rec, cra):
        return And(
            tot >= 0,
            ver >= 0,
            dis >= 0,
            rec >= 0,
            cra >= 0,
            ver + dis <= tot,
            cra <= dis,
            rec <= dis,
        )

    # Base case (0 steps)
    _prove(
        "base case (0 steps) satisfies all counter conservation laws",
        [],
        inv(Int("z0") * 0, Int("z1") * 0, Int("z2") * 0, Int("z3") * 0, Int("z4") * 0),
    )

    # Inductive step: arbitrary state satisfying inv -> next state after 1 step
    tot, ver, dis, rec, cra = Int("tot"), Int("ver"), Int("dis"), Int("rec"), Int("cra")
    is_codeable = Bool("is_codeable")
    trans_ok = Bool("trans_ok")
    exec_ok = Bool("exec_ok")
    agrees = Bool("agrees")
    code_fix_ok = Bool("code_fix_ok")
    logic_fix_ok = Bool("logic_fix_ok")

    # Constraint from compare_nl_and_code: failed exec cannot agree
    domain = [
        inv(tot, ver, dis, rec, cra),
        Implies(Not(exec_ok), Not(agrees)),
    ]

    tot2 = tot + 1
    active = And(is_codeable, trans_ok)
    d_cra = If(And(active, Not(exec_ok)), 1, 0)
    d_ver = If(And(active, agrees), 1, 0)
    d_dis = If(And(active, Not(agrees)), 1, 0)
    # Branch A continues on code_fix_ok; Branch B runs only if not code_fix_ok and breaks on first fix
    d_rec = If(And(active, Not(agrees), Or(code_fix_ok, logic_fix_ok)), 1, 0)

    _prove(
        "inductive step preserves 0 <= ver+dis <= tot, 0 <= cra <= dis, 0 <= rec <= dis",
        domain,
        inv(tot2, ver + d_ver, dis + d_dis, rec + d_rec, cra + d_cra),
    )


# ── 5. Reliability Score & Diagnostic Rate Bounds (src/analysis.py, 98afb47) ──

def verify_reliability_and_diagnostics() -> None:
    print("5. Reliability Score (commit 98afb47) & diagnostic rate bounds")
    tot = Int("steps_total")
    ver = Int("steps_verified")
    dis = Int("steps_disagreed")
    rec = Int("steps_recovered")
    cra = Int("steps_crashed")

    # Conserved step counts from SymmetricCGCoT
    conserved = [
        tot >= 0,
        ver >= 0,
        dis >= 0,
        rec >= 0,
        cra >= 0,
        ver + dis <= tot,
        cra <= dis,
        rec <= dis,
    ]

    # Pre-fix bug 1: disagreement_rate = dis / max(1, ver) * 100 can exceed 100%
    buggy_dis_rate = Real("buggy_dis_rate")
    _expect_counterexample(
        "pre-fix disagreement_rate = dis / max(1, ver) * 100 exceeds 100%",
        conserved + [buggy_dis_rate == ToReal(dis * 100) / ToReal(_z3_max(1, ver))],
        buggy_dis_rate <= 100,
    )

    # Pre-fix bug 2: overwriting per-group steps_crashed with global sum exceeds 100%
    g1_tot, g1_cra = Int("g1_tot"), Int("g1_cra")
    g2_tot, g2_cra = Int("g2_tot"), Int("g2_cra")
    buggy_g1_crash_rate = Real("buggy_g1_crash_rate")
    _expect_counterexample(
        "pre-fix global steps_crashed overwrite violates per-group crash_rate <= 100%",
        [
            g1_tot >= 1, g1_cra >= 0, g1_cra <= g1_tot,
            g2_tot >= 1, g2_cra >= 0, g2_cra <= g2_tot,
            buggy_g1_crash_rate == ToReal((g1_cra + g2_cra) * 100) / ToReal(g1_tot),
        ],
        buggy_g1_crash_rate <= 100,
    )

    # Post-fix formulas in src/analysis.py
    crash_rate = ToReal(cra * 100) / ToReal(_z3_max(1, tot))
    reliability = 100 - crash_rate
    ver_rate = ToReal(ver * 100) / ToReal(_z3_max(1, tot))
    dis_rate = ToReal(dis * 100) / ToReal(_z3_max(1, ver + dis))
    rec_rate = ToReal(rec * 100) / ToReal(_z3_max(1, dis))

    _prove(
        "commit 98afb47: crash_rate & reliability_score in [0, 100] and sum to 100",
        conserved,
        And(
            crash_rate >= 0,
            crash_rate <= 100,
            reliability >= 0,
            reliability <= 100,
            crash_rate + reliability == 100,
            Implies(cra == 0, reliability == 100),
            Implies(And(tot > 0, cra == tot), reliability == 0),
        ),
    )
    _prove(
        "verification_rate, disagreement_rate, recovery_rate all bounded in [0, 100]",
        conserved,
        And(
            ver_rate >= 0, ver_rate <= 100,
            dis_rate >= 0, dis_rate <= 100,
            rec_rate >= 0, rec_rate <= 100,
        ),
    )


# ── 6. Accuracy Bounds & McNemar Soundness (src/analysis.py) ────────

def verify_accuracy_and_mcnemar() -> None:
    print("6. Accuracy bounds & McNemar continuity-corrected soundness")
    n = Int("n")
    n_correct = Int("n_correct")
    acc = ToReal(n_correct) / ToReal(n)
    _prove(
        "accuracy in [0, 1] and accuracy_pct in [0, 100]",
        [n >= 1, n_correct >= 0, n_correct <= n],
        And(acc >= 0, acc <= 1, acc * 100 >= 0, acc * 100 <= 100),
    )

    b01, b10 = Int("b01"), Int("b10")
    pos_disc = [b01 >= 0, b10 >= 0, b01 + b10 > 0]

    # Pre-fix bug: (|b01 - b10| - 1)^2 / (b01 + b10) gives chi2 > 0 when b01 == b10 > 0
    buggy_num = _z3_abs(b01 - b10) - 1
    buggy_chi2 = ToReal(buggy_num * buggy_num) / ToReal(b01 + b10)
    _expect_counterexample(
        "pre-fix McNemar yields chi2 > 0 when b01 == b10 > 0",
        pos_disc + [b01 == b10],
        buggy_chi2 == 0,
    )

    # Post-fix formula: max(0, |b01 - b10| - 1)^2 / (b01 + b10)
    num_ab = _z3_max(0, _z3_abs(b01 - b10) - 1)
    num_ba = _z3_max(0, _z3_abs(b10 - b01) - 1)
    chi2_ab = ToReal(num_ab * num_ab) / ToReal(b01 + b10)
    chi2_ba = ToReal(num_ba * num_ba) / ToReal(b10 + b01)

    _prove(
        "post-fix McNemar is non-negative, symmetric, and 0 when b01 == b10",
        pos_disc,
        And(
            chi2_ab >= 0,
            chi2_ab == chi2_ba,
            Implies(b01 == b10, chi2_ab == 0),
        ),
    )


def main() -> int:
    print("cg-cot Z3 formal invariant verification")
    print("=" * 72)
    verify_compare_nl_and_code()
    verify_majority_vote()
    verify_sandbox_safety()
    verify_cgcot_step_conservation()
    verify_reliability_and_diagnostics()
    verify_accuracy_and_mcnemar()
    print("=" * 72)
    print("ALL INVARIANTS PROVED (UNSAT) AND PRE-FIX COUNTEREXAMPLES CONFIRMED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
