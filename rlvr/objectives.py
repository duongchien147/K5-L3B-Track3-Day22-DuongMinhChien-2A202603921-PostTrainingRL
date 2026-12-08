"""Scalar exercises for grouped policy objectives."""

import math


def _is_finite_num(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _sample_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    mean_val = sum(values) / n
    if n <= 1:
        return mean_val, 0.0
    var = sum((x - mean_val) ** 2 for x in values) / (n - 1)
    return mean_val, math.sqrt(var)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57."""
    if not isinstance(rewards, list) or any(not _is_finite_num(r) for r in rewards):
        raise ValueError("rewards phải là list số hữu hạn (không nhận bool).")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int dương.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải thuộc ('group', 'batch', 'none').")
    if not _is_finite_num(eps) or eps < 0:
        raise ValueError("eps phải là số hữu hạn không âm.")

    if not rewards:
        return [], 0.0

    float_rewards = [float(r) for r in rewards]
    eps_f = float(eps)
    num_groups = len(float_rewards) // G
    _, batch_std = _sample_std(float_rewards) if scale == "batch" else (0.0, 0.0)

    advantages: list[float] = []
    zero_std_groups = 0

    for g in range(num_groups):
        group = float_rewards[g * G : (g + 1) * G]
        mean_g, std_g = _sample_std(group)
        check_std = batch_std if scale == "batch" else std_g
        if check_std <= 1e-8:
            zero_std_groups += 1

        if scale == "group":
            denom = std_g + eps_f
        elif scale == "batch":
            denom = batch_std + eps_f
        else:
            denom = 1.0

        for r in group:
            advantages.append(0.0 if denom == 0.0 else float((r - mean_g) / denom))

    return advantages, float(zero_std_groups / num_groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61."""
    if not _is_finite_num(ratio) or ratio < 0:
        raise ValueError("ratio phải là số hữu hạn không âm.")
    if not _is_finite_num(adv):
        raise ValueError("adv phải là số hữu hạn.")
    if not _is_finite_num(eps_low) or eps_low < 0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    if eps_high is None:
        high = float(eps_low)
    else:
        if not _is_finite_num(eps_high) or eps_high < 0:
            raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")
        high = float(eps_high)

    r = float(ratio)
    a = float(adv)
    low = float(eps_low)
    clipped = min(max(r, 1.0 - low), 1.0 + high)
    return float(-min(r * a, clipped * a))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63."""
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là 'grpo' hoặc 'dapo'.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng số hàng.")

    kept_per_row: list[list[float]] = []
    for row_tok, row_msk in zip(per_token, mask, strict=True):
        if not isinstance(row_tok, list) or not isinstance(row_msk, list) or len(row_tok) != len(row_msk):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        kept: list[float] = []
        for t, m in zip(row_tok, row_msk, strict=True):
            if not _is_finite_num(t):
                raise ValueError("Token loss phải là số hữu hạn.")
            if type(m) is not int or m not in (0, 1):
                raise ValueError("Phần tử mask phải là int 0 hoặc 1.")
            if m == 1:
                kept.append(float(t))
        kept_per_row.append(kept)

    if not per_token:
        return 0.0

    if loss_type == "grpo":
        row_means = [(sum(kept) / len(kept)) if kept else 0.0 for kept in kept_per_row]
        return float(sum(row_means) / len(row_means))

    total_tokens = sum(len(kept) for kept in kept_per_row)
    if total_tokens == 0:
        return 0.0
    total_loss = sum(sum(kept) for kept in kept_per_row)
    return float(total_loss / total_tokens)
