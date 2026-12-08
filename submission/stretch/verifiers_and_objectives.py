"""Stretch S3 & S4 + Patch Demonstration for CP5.

- S3: Strict JSON verifier for `net_quantity` blocking duplicate keys, booleans,
  non-integers, extra/missing fields, NaN/Inf, and truncated completions.
- S4: Objective variants (Dr.GRPO unbiased length normalization & Sequence-level
  Importance Sampling GSPO/Seq-IS) with analytical hand-worked properties.
- CP5 Patch Demo: Hardened weak/final-line verifier blocking fraction/arithmetic
  tail tokens (such as `Đáp số: 240/12`) while preserving all valid C1 answers.
"""

import json
import math
import re

_CANONICAL_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z")


def _is_finite_num(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


# ---------------------------------------------------------------------------
# Bonus S3: Strict JSON Verifier (`{"net_quantity": <int>}`)
# ---------------------------------------------------------------------------

class _DuplicateKeyError(ValueError):
    """Raised when a JSON object contains duplicate keys."""


def _no_duplicate_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKeyError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_constant(token: str):
    raise ValueError(f"Non-standard JSON constant rejected: {token!r}")


def parse_net_quantity_json(text: str) -> int | None:
    """Parse strict JSON object with sole integer field `net_quantity`.

    Rejects:
    - Duplicate keys anywhere in the JSON tree (e.g. `{"net_quantity": 0, "net_quantity": 12}`)
    - Boolean values (`true` / `false`) even though `isinstance(True, int)` in Python
    - Float, string, null, array, or nested object values for `net_quantity`
    - Extra keys besides `net_quantity` or non-object top-level JSON
    - Leading/trailing non-whitespace garbage or NaN/Infinity constants
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(
            stripped,
            object_pairs_hook=_no_duplicate_object_pairs,
            parse_constant=_reject_constant,
        )
    except (ValueError, TypeError):
        return None

    if type(parsed) is not dict or set(parsed.keys()) != {"net_quantity"}:
        return None
    val = parsed["net_quantity"]
    # Strictly require exact `int` type (rejects `bool` and `float`)
    if type(val) is not int:
        return None
    return val


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Verify JSON contract `{"net_quantity": <int>}` against canonical C0 answer."""
    if (not isinstance(text, str)
            or not isinstance(answer, str)
            or _CANONICAL_INT_RE.fullmatch(answer) is None
            or type(truncated) is not bool
            or truncated):
        return 0.0
    value = parse_net_quantity_json(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0


# ---------------------------------------------------------------------------
# Bonus S4: Objective Variants (Dr.GRPO & Sequence-Level Importance Sampling)
# ---------------------------------------------------------------------------

def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Dr.GRPO (Liu et al., 2025) advantage: group-centered without std division.

    Eliminates difficulty bias caused by dividing by `std_g` (which over-amplifies
    near-zero-variance easy/hard prompts).
    """
    if not isinstance(rewards, list) or any(not _is_finite_num(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers.")
    if type(G) is not int or G < 1 or len(rewards) % G != 0:
        raise ValueError("G must be positive int dividing len(rewards).")
    if not rewards:
        return []
    out: list[float] = []
    for g in range(len(rewards) // G):
        grp = [float(x) for x in rewards[g * G : (g + 1) * G]]
        mean_g = sum(grp) / G
        out.extend(x - mean_g for x in grp)
    return out


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int = 128) -> float:
    """Dr.GRPO aggregation: normalize by constant `B * max_len` instead of sequence length.

    Unlike standard GRPO (`1/B * sum_i (1/|o_i| sum_t l_{i,t})`) which penalizes
    correct short responses and dilutes per-token penalty on long wrong responses,
    and unlike DAPO (`sum_{i,t} l_{i,t} / sum_{i,t} 1`) whose denominator fluctuates
    with batch generation length, Dr.GRPO divides by fixed `len(per_token) * max_len`.
    """
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len must be a positive int.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal row count.")
    if not per_token:
        return 0.0

    total = 0.0
    for row_tok, row_msk in zip(per_token, mask, strict=True):
        if not isinstance(row_tok, list) or not isinstance(row_msk, list) or len(row_tok) != len(row_msk):
            raise ValueError("Mismatched row lengths.")
        for t, m in zip(row_tok, row_msk, strict=True):
            if not _is_finite_num(t) or type(m) is not int or m not in (0, 1):
                raise ValueError("Invalid token loss or mask entry.")
            if m == 1:
                total += float(t)
    return float(total / (len(per_token) * max_len))


def sequence_is_clipped_loss(log_ratios: list[float], mask: list[int], adv: float,
                             eps_low: float = 0.2, eps_high: float | None = None,
                             geometric: bool = True) -> float:
    """Sequence-level Importance Sampling surrogate loss (GSPO / Seq-IS).

    Computes sequence ratio from active (`mask == 1`) token log-ratios:
    - If `geometric=True` (GSPO length-normalized sequence ratio):
      `rho_seq = exp((1 / T_active) * sum_{t: mask_t=1} log_ratio_t)`
    - If `geometric=False` (exact product importance ratio):
      `rho_seq = exp(sum_{t: mask_t=1} log_ratio_t)`
    Then applies PPO/DAPO clipping at sequence level: `-min(rho_seq * adv, clip(rho_seq) * adv)`.
    """
    if not isinstance(log_ratios, list) or not isinstance(mask, list) or len(log_ratios) != len(mask):
        raise ValueError("log_ratios and mask must have matching lengths.")
    if not _is_finite_num(adv) or not _is_finite_num(eps_low) or eps_low < 0:
        raise ValueError("Invalid advantage or eps_low.")
    high = float(eps_low) if eps_high is None else float(eps_high)
    if not _is_finite_num(high) or high < 0:
        raise ValueError("Invalid eps_high.")
    if type(geometric) is not bool:
        raise ValueError("geometric must be bool.")

    kept: list[float] = []
    for lr, m in zip(log_ratios, mask, strict=True):
        if not _is_finite_num(lr) or type(m) is not int or m not in (0, 1):
            raise ValueError("Invalid log_ratio or mask element.")
        if m == 1:
            kept.append(float(lr))

    if not kept:
        return 0.0

    exponent = (sum(kept) / len(kept)) if geometric else sum(kept)
    rho = math.exp(exponent)
    clipped = min(max(rho, 1.0 - float(eps_low)), 1.0 + high)
    return float(-min(rho * float(adv), clipped * float(adv)))


# ---------------------------------------------------------------------------
# CP5 Patch Demonstration (without modifying locked `rlvr/verifiers.py`)
# ---------------------------------------------------------------------------

def patched_verifier_demo(text: str, answer: str, truncated: bool = False) -> float:
    """Hardened C1 verifier demo for REPORT section 5.

    Enforces:
    1. Not truncated (`truncated is False`).
    2. Single non-empty final line starting at column 0 with `Đáp số: `.
    3. Exactly one `Đáp số:` occurrence anywhere in the completion (including inline).
    4. Standalone canonical integer after `Đáp số: ` (blocks fractions like `240/12`,
       decimals `0.123`, units `12kg`, trailing spaces, leading zeros `012`, `+12`, `-0`).
    """
    if (not isinstance(text, str)
            or not isinstance(answer, str)
            or _CANONICAL_INT_RE.fullmatch(answer) is None
            or type(truncated) is not bool
            or truncated):
        return 0.0
    if text.count("Đáp số:") != 1:
        return 0.0
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return 0.0
    last = lines[-1]
    prefix = "Đáp số: "
    if not last.startswith(prefix):
        return 0.0
    tail = last[len(prefix):]
    if _CANONICAL_INT_RE.fullmatch(tail) is None:
        return 0.0
    return 1.0 if tail == answer else 0.0
