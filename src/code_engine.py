"""NL→Python translator, sandboxed executor, and NL-vs-code comparator."""

from __future__ import annotations

import ast
import logging
import re
import subprocess
import sys
import textwrap
from functools import lru_cache

from .config import CODE_EXEC_TIMEOUT_S
from .models import CodeResult, ReasoningStep

logger = logging.getLogger(__name__)

# ── Blocked imports (safety) ────────────────────────────────────────

_BLOCKED_MODULES = frozenset({
    "os", "sys", "shutil", "subprocess", "socket",
    "http", "urllib", "pathlib", "signal", "ctypes", "importlib",
})

_BLOCKED_IMPORTS = re.compile(
    r"\b(?:import\s+[^;\n]*\b(?:os|sys|shutil|subprocess|socket|http|urllib|pathlib|signal|ctypes|importlib)\b"
    r"|from\s+(?:os|sys|shutil|subprocess|socket|http|urllib|pathlib|signal|ctypes|importlib)(?:\.\w+)*\s+import"
    r"|__import__\s*\()",
    re.IGNORECASE,
)

_RE_USES_SYMPY = re.compile(r"\bsympy\b")
_BOOL_MAP = {
    "true": "true", "false": "false",
    "yes": "true", "no": "false",
    "unknown": "unknown", "uncertain": "unknown",
}
_SYMPY_FUNCS = None


def _has_blocked_import(code: str) -> bool:
    """Return True if *code* imports a forbidden module or calls __import__."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return bool(_BLOCKED_IMPORTS.search(code))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] in _BLOCKED_MODULES for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in _BLOCKED_MODULES:
                return True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                return True
    return False


# ── Prompt for code translation ─────────────────────────────────────

CODE_TRANSLATE_SYSTEM = textwrap.dedent("""\
You are a code-grounding assistant. Your job is to translate a natural language
reasoning step into a short Python snippet that COMPUTES the result independently.

RULES:
1. Translate the PREMISES and OPERATIONS — do NOT hardcode the conclusion.
2. The code must PRINT exactly one value on the last line: the computed answer.
3. Use only the Python standard library (math, fractions, itertools, etc.) and sympy.
4. Do NOT import os, sys, subprocess, or any I/O libraries.
5. Keep the code under 20 lines.
""")

CODE_TRANSLATE_USER = textwrap.dedent("""\
Reasoning step:
{nl_reasoning}

Conclusion claimed: {conclusion}

Write a Python snippet that computes the result from the premises. The last
line must be a print() statement with the computed answer.
""")


def build_translation_prompt(step: ReasoningStep) -> tuple[str, str]:
    """Return (system, user) prompts for code translation."""
    user = CODE_TRANSLATE_USER.format(
        nl_reasoning=step.nl_reasoning,
        conclusion=step.conclusion,
    )
    return CODE_TRANSLATE_SYSTEM, user


# ── Sandboxed executor ──────────────────────────────────────────────

def execute_code(code: str, timeout: int = CODE_EXEC_TIMEOUT_S) -> CodeResult:
    """Run *code* in an isolated subprocess, return captured output."""
    if _has_blocked_import(code):
        return CodeResult(
            executed=False,
            stderr="Blocked: code contains forbidden imports.",
        )

    prefix = "import math\n"
    if _RE_USES_SYMPY.search(code):
        prefix += "import sympy\n"

    try:
        result = subprocess.run(
            [sys.executable, "-c", prefix + code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return CodeResult(
            executed=(result.returncode == 0),
            stdout=result.stdout.strip(),
            stderr=result.stderr.strip(),
            timed_out=False,
        )
    except subprocess.TimeoutExpired:
        return CodeResult(executed=False, timed_out=True, stderr="Timed out.")
    except Exception as exc:
        return CodeResult(executed=False, stderr=str(exc))


# ── Comparator ──────────────────────────────────────────────────────

def _normalize(s: str) -> str:
    """Lowercase, strip whitespace, remove trailing periods."""
    return s.lower().strip().rstrip(".")


def _try_float(s: str) -> float | None:
    """Parse a string as float, return None on failure."""
    try:
        return float(s.replace(",", "").strip())
    except (ValueError, TypeError):
        return None


def _get_sympy():
    global _SYMPY_FUNCS
    if _SYMPY_FUNCS is None:
        from sympy import simplify, sympify
        _SYMPY_FUNCS = (sympify, simplify)
    return _SYMPY_FUNCS


@lru_cache(maxsize=1024)
def _try_sympy_eq(a: str, b: str) -> bool | None:
    """Check symbolic equality via SymPy (e.g. 1/2 == 0.5)."""
    if not a or not b or "$" in a or "$" in b or len(a.split()) > 6 or len(b.split()) > 6:
        return None
    try:
        sympify, simplify = _get_sympy()
        sa = sympify(a, evaluate=False)
        sb = sympify(b, evaluate=False)
        return bool(simplify(sa - sb) == 0)
    except Exception:
        return None


def compare_nl_and_code(
    nl_conclusion: str,
    code_result: CodeResult,
) -> CodeResult:
    """Decide whether the NL conclusion agrees with the code output.

    Mutates and returns *code_result* with `agrees_with_nl` (True/False/None).
    """
    if not code_result.executed or not code_result.stdout:
        code_result.agrees_with_nl = None
        return code_result

    code_out = code_result.stdout.splitlines()[-1].strip()
    code_result.code_answer = code_out

    nl_norm = _normalize(nl_conclusion)
    code_norm = _normalize(code_out)

    # Exact match (only when non-empty)
    if nl_norm and nl_norm == code_norm:
        code_result.agrees_with_nl = True
        return code_result

    # Numeric comparison (tolerant)
    nl_f = _try_float(nl_norm)
    code_f = _try_float(code_norm)
    if nl_f is not None and code_f is not None:
        code_result.agrees_with_nl = abs(nl_f - code_f) < 1e-6
        return code_result

    # Boolean / label comparison (before SymPy to avoid unnecessary symbolic parsing)
    nl_bool = _BOOL_MAP.get(nl_norm)
    code_bool = _BOOL_MAP.get(code_norm)
    if nl_bool and code_bool:
        code_result.agrees_with_nl = nl_bool == code_bool
        return code_result

    # SymPy symbolic comparison
    is_eq = _try_sympy_eq(nl_norm, code_norm)
    if is_eq is not None:
        code_result.agrees_with_nl = is_eq
        return code_result

    # Containment check (only when both normalized strings are non-empty)
    if nl_norm and code_norm and (nl_norm in code_norm or code_norm in nl_norm):
        code_result.agrees_with_nl = True
        return code_result

    code_result.agrees_with_nl = False
    return code_result
