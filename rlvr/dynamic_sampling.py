"""Online Dynamic Sampling of DAPO as a pure-Python batch planner.

`gpu/dynamic_sampling.py` gọi đúng lớp này bên trong GRPOTrainer: mỗi vòng sinh, trainer đưa
reward từng nhóm vào `offer`, hỏi `done` để biết có cần sinh thêm prompt mới không, rồi lấy
`take` để ghép batch huấn luyện. Lớp không biết gì về tensor hay model, nên chấm được trên CPU.
"""

import math


def _is_finite_num(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def is_signal_group(rewards: list[float], tol: float = 1e-6) -> bool:
    """Trả True nếu nhóm có tín hiệu học (signal group), xem slide 57 và 62."""
    if not isinstance(rewards, list) or len(rewards) < 2:
        raise ValueError("rewards phải là list có ít nhất 2 phần tử.")
    if any(not _is_finite_num(r) for r in rewards):
        raise ValueError("Mỗi phần tử trong rewards phải là số hữu hạn (không nhận bool).")
    if not _is_finite_num(tol) or tol < 0:
        raise ValueError("tol phải là số hữu hạn không âm.")
    return (max(rewards) - min(rewards)) > float(tol)


class DynamicSampler:
    """Gom nhóm có tín hiệu cho đến khi đủ `need` nhóm hoặc hết `max_rounds` vòng sinh."""

    def __init__(self, need: int, max_rounds: int = 3, tol: float = 1e-6):
        if type(need) is not int or need < 1:
            raise ValueError("need phải là int dương.")
        if type(max_rounds) is not int or max_rounds < 1:
            raise ValueError("max_rounds phải là int dương.")
        if not _is_finite_num(tol) or tol < 0:
            raise ValueError("tol phải là số hữu hạn không âm.")

        self.need = need
        self.max_rounds = max_rounds
        self.tol = float(tol)
        self.rounds = 0
        self.groups_generated = 0
        self._kept: list[int] = []
        self._spare: list[int] = []

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        """Nhận reward của các nhóm trong một vòng, trả chỉ số toàn cục của nhóm được giữ."""
        if self.done():
            raise RuntimeError("DynamicSampler đã kết thúc (done() là True).")
        if not isinstance(group_rewards, list):
            raise ValueError("group_rewards phải là list các nhóm reward.")

        signals = [is_signal_group(grp, self.tol) for grp in group_rewards]
        kept_this_round: list[int] = []
        base_idx = self.groups_generated

        for offset, has_signal in enumerate(signals):
            global_idx = base_idx + offset
            if has_signal:
                if len(self._kept) < self.need:
                    self._kept.append(global_idx)
                    kept_this_round.append(global_idx)
            else:
                self._spare.append(global_idx)

        self.rounds += 1
        self.groups_generated += len(group_rewards)
        return kept_this_round

    def done(self) -> bool:
        """True khi đã giữ đủ need nhóm có tín hiệu hoặc đã dùng hết max_rounds vòng."""
        return len(self._kept) >= self.need or self.rounds >= self.max_rounds

    def missing(self) -> int:
        """Số nhóm có tín hiệu còn thiếu để đủ need (không âm)."""
        return max(0, self.need - len(self._kept))

    def take(self) -> dict:
        """Trả kế hoạch ghép batch, chỉ gọi được khi done() là True (nếu không: RuntimeError)."""
        if not self.done():
            raise RuntimeError("Chỉ gọi take() sau khi done() là True.")
        deficit = max(0, self.need - len(self._kept))
        filled = list(self._spare[:deficit])
        kept = list(self._kept)
        return {
            "kept": kept,
            "filled": filled,
            "rounds": self.rounds,
            "groups_generated": self.groups_generated,
            "need": self.need,
            "signal_rate": float(len(kept) / self.need),
        }
