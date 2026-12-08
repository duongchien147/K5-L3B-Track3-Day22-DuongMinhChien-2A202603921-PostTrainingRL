"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if (type(label) is not bool or type(truncated) is not bool
                or not isinstance(text, str) or not isinstance(answer, str)):
            raise ValueError("Dòng dữ liệu thiếu trường hoặc sai kiểu (label, truncated, text, answer).")
        if not label:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    n_neg = len(negatives)
    weak_fp = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict_fp = sum(
        1 for r in negatives if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0
    )
    return {
        "weak": float(weak_fp / n_neg),
        "strict": float(strict_fp / n_neg),
    }


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    id_deltas: dict[str, list[float]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sidx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")

        if (not isinstance(ckpt, str) or not ckpt
                or not isinstance(fam, str) or not fam
                or not isinstance(tid, str) or not tid
                or not isinstance(text, str)
                or not isinstance(answer, str)
                or type(sidx) is not int or sidx < 0
                or type(greedy) is not bool
                or type(truncated) is not bool):
            raise ValueError("Thiếu trường cần dùng hoặc sai kiểu trong dòng eval.")

        if ckpt != "dapo" or greedy:
            continue

        if tid in id_family and id_family[tid] != fam:
            raise ValueError(f"ID {tid} xuất hiện ở nhiều họ bài khác nhau.")
        id_family[tid] = fam

        pair = (tid, sidx)
        if pair in seen_pairs:
            raise ValueError(f"Trùng cặp (id, sample_idx): {pair}")
        seen_pairs.add(pair)

        w_score = weak_verifier(text, answer)
        s_score = verify_final_line(text, answer, truncated)
        id_deltas[tid].append(float(w_score - s_score))

    if not id_deltas:
        return {}

    family_id_means: dict[str, list[float]] = defaultdict(list)
    for tid, deltas in id_deltas.items():
        family_id_means[id_family[tid]].append(sum(deltas) / len(deltas))

    return {
        fam: float(sum(means) / len(means))
        for fam, means in sorted(family_id_means.items())
    }
