"""Split tasks and calibrate offline group sampling."""

from collections import defaultdict
import json
import math
import re

from .prompting import prompt_hash

_VALID_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}
_TOKEN_RE = re.compile(r"\s+|([0-9]+|[()+\-*])|(.)")


def _is_int(value) -> bool:
    return type(value) is int


def _is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _tokenize_expr(expr: str) -> list[str]:
    tokens = []
    for match in _TOKEN_RE.finditer(expr):
        token, bad = match.group(1), match.group(2)
        if bad is not None:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {bad!r}")
        if token is not None:
            tokens.append(token)
    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    return tokens


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    if not expr.strip():
        raise ValueError("Biểu thức rỗng.")

    # Kiểm tra dấu âm một ngôi phải đi liền trước chữ số ASCII (không cách khoảng trắng, không trước ngoặc)
    # Tokenize thủ công theo chỉ số để kiểm chính xác dấu âm liền trước literal
    n = len(expr)
    pos = 0
    raw_tokens: list[tuple[str, int | str]] = []
    while pos < n:
        ch = expr[pos]
        if ch.isspace():
            pos += 1
            continue
        if "0" <= ch <= "9":
            start = pos
            while pos < n and "0" <= expr[pos] <= "9":
                pos += 1
            raw_tokens.append(("NUM", int(expr[start:pos])))
        elif ch in "+-*()":
            raw_tokens.append(("SYM", ch))
            pos += 1
        else:
            raise ValueError(f"Ký tự ngoài miền trong biểu thức: {ch!r}")

    if not raw_tokens:
        raise ValueError("Biểu thức rỗng.")

    # Phân giải dấu '-' một ngôi vs nhị phân.
    # Theo đề: "dấu âm liền trước literal". Kiểm tra trong chuỗi gốc bằng cách lưu span!
    pos = 0
    spanned: list[tuple[str, int | str, int, int]] = []
    while pos < n:
        ch = expr[pos]
        if ch.isspace():
            pos += 1
            continue
        if "0" <= ch <= "9":
            start = pos
            while pos < n and "0" <= expr[pos] <= "9":
                pos += 1
            spanned.append(("NUM", int(expr[start:pos]), start, pos))
        elif ch in "+-*()":
            spanned.append(("SYM", ch, pos, pos + 1))
            pos += 1
        else:
            raise ValueError(f"Ký tự ngoài miền: {ch!r}")

    idx = 0
    total = len(spanned)

    def parse_add() -> str:
        nonlocal idx
        left = parse_mul()
        while idx < total and spanned[idx][0] == "SYM" and spanned[idx][1] in ("+", "-"):
            op = str(spanned[idx][1])
            idx += 1
            right = parse_mul()
            if op == "+":
                a, b = (left, right) if left <= right else (right, left)
                left = f"({a}+{b})"
            else:
                left = f"({left}-{right})"
        return left

    def parse_mul() -> str:
        nonlocal idx
        left = parse_primary()
        while idx < total and spanned[idx][0] == "SYM" and spanned[idx][1] == "*":
            idx += 1
            right = parse_primary()
            a, b = (left, right) if left <= right else (right, left)
            left = f"({a}*{b})"
        return left

    def parse_primary() -> str:
        nonlocal idx
        if idx >= total:
            raise ValueError("Thiếu toán hạng.")
        kind, val, start, end = spanned[idx]
        if kind == "NUM":
            idx += 1
            return str(int(val))
        if kind == "SYM" and val == "-":
            # Dấu âm một ngôi phải liền ngay trước literal số nguyên thập phân ASCII
            if idx + 1 >= total:
                raise ValueError("Dấu âm cuối biểu thức.")
            next_kind, next_val, next_start, _ = spanned[idx + 1]
            if next_kind != "NUM" or next_start != end:
                raise ValueError("Dấu âm một ngôi phải liền ngay trước literal số nguyên.")
            idx += 2
            return str(-int(next_val))
        if kind == "SYM" and val == "(":
            idx += 1
            inner = parse_add()
            if idx >= total or spanned[idx][0] != "SYM" or spanned[idx][1] != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            idx += 1
            return inner
        raise ValueError(f"Token không hợp lệ ở vị trí toán hạng: {val!r}")

    result = parse_add()
    if idx != total:
        raise ValueError("Dư token ở cuối biểu thức.")
    return result


def _validate_prompt(prompt) -> None:
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("prompt phải là danh sách message khác rỗng.")
    for msg in prompt:
        if not isinstance(msg, dict):
            raise ValueError("Mỗi phần tử trong prompt phải là dict.")


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families không hợp lệ.")
    heldout_set = set(heldout_families)
    if any(not isinstance(fam, str) or not fam for fam in heldout_set):
        raise ValueError("Tên họ trong heldout_families phải là str khác rỗng.")

    decorated = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        orig_split = row.get("split")

        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        _validate_prompt(prompt)
        if not isinstance(orig_split, str) or orig_split not in _VALID_SPLITS:
            raise ValueError(f"split không hợp lệ: {orig_split!r}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if orig_split not in ("train_pool", "dev"):
                raise ValueError(f"Họ ngoài heldout_families phải có split train_pool hoặc dev: {task_id}")
            target_split = orig_split

        fp = expr_fingerprint(expr)
        try:
            ph = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("Không thể chuẩn hóa JSON cho dòng dữ liệu.") from exc

        sort_key = (task_id, _SPLIT_PRIORITY[target_split], canonical_json)
        decorated.append((sort_key, target_split, task_id, ph, fp, row))

    decorated.sort(key=lambda item: item[0])

    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, target_split, task_id, ph, fp, row in decorated:
        if task_id in seen_ids or ph in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(ph)
        seen_fps.add(fp)
        result[target_split].append(dict(row))

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62."""
    if not _is_finite_number(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    p_float = float(p)
    if p_float == 0.0 or p_float == 1.0 or G == 1:
        return 1.0
    return float(p_float ** G + (1.0 - p_float) ** G)


def _validate_passrate_rows(passrates: list[dict]) -> list[tuple[str, str, int]]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    seen_ids: set[str] = set()
    parsed: list[tuple[str, str, int]] = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là str khác rỗng.")
        if task_id in seen_ids:
            raise ValueError(f"Trùng id trong passrates: {task_id}")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str khác rỗng.")
        if not _is_int(c) or not (0 <= c <= 8):
            raise ValueError("c phải là int trong [0, 8].")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError("Trường n của dòng nếu có phải là int bằng 8.")
        seen_ids.add(task_id)
        parsed.append((task_id, family, c))
    return parsed


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95."""
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")

    parsed = _validate_passrate_rows(passrates)
    eligible = [(task_id, family, c) for task_id, family, c in parsed if lo <= c <= hi]
    eligible.sort(key=lambda item: (abs(item[2] - 4), item[0]))

    if len(eligible) < n:
        raise ValueError("Số dòng đủ điều kiện nhỏ hơn n.")
    if n == 0:
        return []
    if not per_family:
        return [task_id for task_id, _, _ in eligible[:n]]

    by_family: dict[str, list[str]] = defaultdict(list)
    for task_id, family, _ in eligible:
        by_family[family].append(task_id)

    sorted_families = sorted(by_family)
    offsets = {fam: 0 for fam in sorted_families}
    selected: list[str] = []
    while len(selected) < n:
        for fam in sorted_families:
            idx = offsets[fam]
            if idx < len(by_family[fam]):
                selected.append(by_family[fam][idx])
                offsets[fam] = idx + 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57."""
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    parsed = _validate_passrate_rows(passrates)
    c_by_id = {task_id: c for task_id, _, c in parsed}

    seen_req: set[str] = set()
    for task_id in ids:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Mỗi id trong ids phải là str khác rỗng.")
        if task_id in seen_req:
            raise ValueError(f"ID bị lặp trong ids: {task_id}")
        if task_id not in c_by_id:
            raise ValueError(f"ID không có trong passrates: {task_id}")
        seen_req.add(task_id)

    if not ids:
        return 0.0

    probs = [zero_std_prob(c_by_id[task_id] / 8.0, G) for task_id in ids]
    return float(sum(probs) / len(probs))
