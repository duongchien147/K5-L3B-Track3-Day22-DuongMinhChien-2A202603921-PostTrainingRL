"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_finite_num(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90."""
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Đòi hỏi 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93."""
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, families phải là dict.")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters phải là int dương.")
    if type(seed) is not int:
        raise ValueError("seed phải là int.")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("Ba dict a, b, families phải có cùng tập ID khác rỗng.")
    if any(not isinstance(tid, str) or not tid for tid in keys):
        raise ValueError("Mỗi ID phải là str khác rỗng.")
    if any(not _is_finite_num(a[tid]) or not _is_finite_num(b[tid]) for tid in keys):
        raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
    if any(not isinstance(families[tid], str) or not families[tid] for tid in keys):
        raise ValueError("Mỗi tên họ trong families phải là str khác rỗng.")

    sorted_ids = sorted(keys)
    deltas = {tid: float(a[tid] - b[tid]) for tid in sorted_ids}
    point_est = sum(deltas.values()) / len(sorted_ids)

    by_family: dict[str, list[float]] = defaultdict(list)
    for tid in sorted_ids:
        by_family[families[tid]].append(deltas[tid])
    sorted_families = sorted(by_family.keys())

    total_n = len(sorted_ids)
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        sample_sum = 0.0
        for fam in sorted_families:
            fam_deltas = by_family[fam]
            m = len(fam_deltas)
            for _ in range(m):
                sample_sum += fam_deltas[rng.randrange(m)]
        boot_means.append(sample_sum / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (point_est, boot_means[lo_idx], boot_means[hi_idx])


def _validate_k_list(k_list) -> list[int]:
    if not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list phải là dãy int dương.")
    ks: list[int] = []
    seen: set[int] = set()
    for k in k_list:
        if type(k) is not int or k < 1 or k in seen:
            raise ValueError("k_list phải gồm các int dương duy nhất.")
        seen.add(k)
        ks.append(k)
    return ks


def _compute_subset_metrics(subset: list[dict], ks: list[int]) -> dict:
    by_id_regular: dict[str, list[int]] = defaultdict(list)
    greedy_corrects: list[int] = []

    for row in subset:
        if row["greedy"]:
            greedy_corrects.append(row["correct"])
        else:
            by_id_regular[row["id"]].append(row["correct"])

    sorted_ids = sorted(by_id_regular.keys())
    out: dict = {}
    for k in ks:
        vals = [pass_at_k(len(by_id_regular[tid]), sum(by_id_regular[tid]), k) for tid in sorted_ids]
        out[f"pass_at_{k}"] = sum(vals) / len(vals)

    out["greedy_accuracy"] = sum(greedy_corrects) / len(greedy_corrects)
    total_rows = len(subset)
    out["format_rate"] = sum(1 if row["formatted"] else 0 for row in subset) / total_rows
    out["truncation_rate"] = sum(1 if row["truncated"] else 0 for row in subset) / total_rows
    out["mean_length"] = sum(row["length"] for row in subset) / total_rows
    return out


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    ks = _validate_k_list(k_list)
    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    pair_family: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_regular_count: dict[tuple[str, str], int] = defaultdict(int)
    pair_greedy_count: dict[tuple[str, str], int] = defaultdict(int)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        sidx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if (not isinstance(ckpt, str) or not ckpt
                or not isinstance(fam, str) or not fam
                or not isinstance(tid, str) or not tid):
            raise ValueError("checkpoint, family, id phải là str khác rỗng.")
        if type(sidx) is not int or sidx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if type(length) is not int or length < 0:
            raise ValueError("length phải là int không âm.")

        pair = (ckpt, tid)
        if pair in pair_family and pair_family[pair] != fam:
            raise ValueError(f"Cặp {pair} có nhiều hơn một family.")
        pair_family[pair] = fam

        if sidx in pair_samples[pair]:
            raise ValueError(f"Trùng sample_idx {sidx} trong cặp {pair}.")
        pair_samples[pair].add(sidx)

        if greedy:
            pair_greedy_count[pair] += 1
        else:
            pair_regular_count[pair] += 1

        by_ckpt[ckpt].append(row)

    max_k = max(ks) if ks else 1
    for pair in pair_family:
        if pair_greedy_count[pair] != 1:
            raise ValueError(f"Cặp {pair} phải có đúng một dòng greedy.")
        if pair_regular_count[pair] < 1:
            raise ValueError(f"Cặp {pair} phải có ít nhất một mẫu thường.")
        if any(k > pair_regular_count[pair] for k in ks):
            raise ValueError(f"k vượt số mẫu thường của cặp {pair} (tối đa {max_k}).")

    result: dict = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        ckpt_summary = _compute_subset_metrics(ckpt_rows, ks)
        by_fam_rows: dict[str, list[dict]] = defaultdict(list)
        for row in ckpt_rows:
            by_fam_rows[row["family"]].append(row)
        ckpt_summary["by_family"] = {
            fam: _compute_subset_metrics(by_fam_rows[fam], ks)
            for fam in sorted(by_fam_rows.keys())
        }
        result[ckpt] = ckpt_summary

    return result
