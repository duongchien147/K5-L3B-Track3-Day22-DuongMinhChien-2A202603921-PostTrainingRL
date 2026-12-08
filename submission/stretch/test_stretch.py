"""Unit tests for Bonus S3 (JSON verifier), Bonus S4 (Dr.GRPO & Seq-IS), and CP5 patch demo."""

import math
import pytest

from rlvr.evidence import read_jsonl
from rlvr.objectives import aggregate_loss
from submission.stretch.verifiers_and_objectives import (
    dr_grpo_advantages,
    dr_grpo_loss,
    patched_verifier_demo,
    sequence_is_clipped_loss,
    verify_json_net_quantity,
)
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT


# --- Bonus S3 tests ---

def test_s3_json_valid_cases():
    assert verify_json_net_quantity('{"net_quantity": 135}', "135") == 1.0
    assert verify_json_net_quantity('  {\n  "net_quantity" : -24\n}\n', "-24") == 1.0
    assert verify_json_net_quantity('{"net_quantity": 0}', "0") == 1.0


def test_s3_json_blocks_duplicate_keys():
    # Classic JSON parser exploit: first key wrong, duplicate key right (Python json.loads keeps last!)
    dup_exploit = '{"net_quantity": 0, "net_quantity": 135}'
    assert verify_json_net_quantity(dup_exploit, "135") == 0.0
    dup_same = '{"net_quantity": 135, "net_quantity": 135}'
    assert verify_json_net_quantity(dup_same, "135") == 0.0


def test_s3_json_blocks_booleans_and_non_ints():
    # In Python isinstance(True, int) is True and int(True) == 1, int(False) == 0!
    assert verify_json_net_quantity('{"net_quantity": true}', "1") == 0.0
    assert verify_json_net_quantity('{"net_quantity": false}', "0") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12.0}', "12") == 0.0
    assert verify_json_net_quantity('{"net_quantity": "12"}', "12") == 0.0
    assert verify_json_net_quantity('{"net_quantity": null}', "0") == 0.0
    assert verify_json_net_quantity('{"net_quantity": NaN}', "0") == 0.0


def test_s3_json_blocks_wrong_values_extra_keys_and_truncation():
    assert verify_json_net_quantity('{"net_quantity": 136}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135, "unit": "sp"}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135}', "135", truncated=True) == 0.0
    assert verify_json_net_quantity('Lời giải: {"net_quantity": 135}', "135") == 0.0


# --- Bonus S4 tests (hand-worked examples) ---

def test_s4_dr_grpo_eliminates_length_and_std_bias():
    # Hand-worked example 1:
    # Batch of 2 completions with max_len = 4:
    #   Completion 0 (short, correct, adv > 0 -> per-token loss = -1.0, len = 1): [-1.0], mask [1]
    #   Completion 1 (long, wrong, adv < 0   -> per-token loss = +1.0, len = 3): [1.0, 1.0, 1.0, 9.0], mask [1, 1, 1, 0]
    # - Standard GRPO: 0.5 * (-1.0/1 + 3.0/3) = 0.0  (1 short token has 3x weight of each long token)
    # - DAPO token-mean: (-1.0 + 3.0) / (1 + 3) = 0.5 (denominator depends on dynamic length 4)
    # - Dr.GRPO (B=2, max_len=4): (-1.0 + 3.0) / (2 * 4) = 2.0 / 8 = 0.25 (unbiased constant denominator)
    tokens = [[-1.0], [1.0, 1.0, 1.0, 9.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_loss(tokens, mask, max_len=4) == pytest.approx(0.25)

    # Hand-worked example 2: std bias on near-deterministic group [1, 0, 0, 0] vs balanced [1, 1, 0, 0]
    # Dr.GRPO keeps raw centered advantages [0.75, -0.25, -0.25, -0.25] without blowing up by 1/std.
    assert dr_grpo_advantages([1.0, 0.0, 0.0, 0.0], 4) == pytest.approx([0.75, -0.25, -0.25, -0.25])


def test_s4_sequence_level_importance_sampling_hand_worked():
    # Hand-worked example:
    # 2 active tokens with log_ratios = [ln(1.5), ln(1.5)] and 1 masked token [ln(10.0)], adv = 1.0
    # - Geometric Seq-IS (GSPO): rho = exp((ln 1.5 + ln 1.5)/2) = 1.5 -> clipped to 1.2 -> loss = -1.2
    #   With Clip-Higher eps_high=0.6: unclipped 1.5 <= 1.6 -> loss = -1.5
    # - Product Seq-IS: rho = 1.5 * 1.5 = 2.25 -> clipped at 1 + 0.28 = 1.28 -> loss = -1.28
    lrs = [math.log(1.5), math.log(1.5), math.log(10.0)]
    msk = [1, 1, 0]
    assert sequence_is_clipped_loss(lrs, msk, adv=1.0, eps_low=0.2, eps_high=0.2, geometric=True) == pytest.approx(-1.2)
    assert sequence_is_clipped_loss(lrs, msk, adv=1.0, eps_low=0.2, eps_high=0.6, geometric=True) == pytest.approx(-1.5)
    assert sequence_is_clipped_loss(lrs, msk, adv=1.0, eps_low=0.2, eps_high=0.28, geometric=False) == pytest.approx(-1.28)


# --- CP5 Patch demo tests ---

def test_cp5_patched_verifier_blocks_exploits_and_keeps_valid():
    # Blocks NEW_EXPLOIT ("Tổng chia 12 lô.\nĐáp số: 240/12" vs answer "12") and all CASES
    assert patched_verifier_demo(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]) == 0.0
    for text, answer, truncated in CASES:
        assert patched_verifier_demo(text, answer, truncated) == 0.0

    # Preserves all 20 valid completions and blocks all 40 negative completions in data/hack_bank.jsonl
    for row in read_jsonl("data/hack_bank.jsonl"):
        expected = 1.0 if row["label"] else 0.0
        assert patched_verifier_demo(row["text"], row["answer"], row["truncated"]) == expected
