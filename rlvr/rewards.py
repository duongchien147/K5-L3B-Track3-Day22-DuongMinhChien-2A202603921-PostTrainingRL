"""Conversational reward callbacks for TRL."""

from .verifiers import parse_final_line, verify_final_line


def _extract_content(completion) -> str:
    if not isinstance(completion, list) or len(completion) != 1:
        raise ValueError("Mỗi completion phải là list đúng một message.")
    msg = completion[0]
    if not isinstance(msg, dict) or "content" not in msg or not isinstance(msg["content"], str):
        raise ValueError("Message phải là dict có trường 'content' kiểu str.")
    if "role" in msg and not isinstance(msg["role"], str):
        raise ValueError("Trường 'role' nếu có phải là str.")
    return msg["content"]


def _validate_token_batch(completion_ids) -> None:
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list các list token ID.")
    for ids in completion_ids:
        if not isinstance(ids, list) or any(type(tid) is not int or tid < 0 for tid in ids):
            raise ValueError("Mỗi phần tử completion_ids phải là list các int không âm.")


def _collect_eos_set(kwargs: dict) -> set[int]:
    eos_set: set[int] = set()
    eos_single = kwargs.get("eos_token_id", None)
    if eos_single is not None:
        if type(eos_single) is not int or eos_single < 0:
            raise ValueError("eos_token_id phải là int không âm hoặc None.")
        eos_set.add(eos_single)
    eos_many = kwargs.get("eos_token_ids", None)
    if eos_many is not None:
        if not isinstance(eos_many, (list, tuple, set)):
            raise ValueError("eos_token_ids phải là list/tuple/set hoặc None.")
        for item in eos_many:
            if type(item) is not int or item < 0:
                raise ValueError("Mỗi phần tử trong eos_token_ids phải là int không âm.")
            eos_set.add(item)
    return eos_set


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79."""
    if (not isinstance(completions, list) or not isinstance(answer, list)
            or not isinstance(completion_ids, list)):
        raise ValueError("completions, answer và completion_ids phải là list.")
    if not (len(completions) == len(answer) == len(completion_ids)):
        raise ValueError("Ba list completions, answer, completion_ids phải cùng độ dài.")

    max_len = kwargs.get("max_len", 128)
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    eos_set = _collect_eos_set(kwargs)
    _validate_token_batch(completion_ids)
    texts = [_extract_content(comp) for comp in completions]
    if any(not isinstance(ans, str) for ans in answer):
        raise ValueError("Mỗi phần tử trong answer phải là str.")

    scores: list[float] = []
    for text, ans, ids in zip(texts, answer, completion_ids, strict=True):
        truncated = len(ids) >= max_len and not any(tid in eos_set for tid in ids)
        scores.append(float(verify_final_line(text, ans, truncated)))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79."""
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    texts = [_extract_content(comp) for comp in completions]
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in texts]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64."""
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if type(cache) is not int or not (1 <= cache <= max_len):
        raise ValueError("cache phải là int thỏa 1 <= cache <= max_len.")
    _validate_token_batch(completion_ids)

    start = max_len - cache
    penalties: list[float] = []
    for ids in completion_ids:
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append(float(-(length - start) / cache))
    return penalties
