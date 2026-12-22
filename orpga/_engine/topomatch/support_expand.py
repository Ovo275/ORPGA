from __future__ import annotations

from typing import Dict, Set


def _iou(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 0.0
    u = a | b
    if not u:
        return 0.0
    return len(a & b) / len(u)


def _project_neighbors(neighbors_left: set[int], mapping: dict[int, int]) -> set[int]:
    return {mapping[n] for n in neighbors_left if n in mapping}


def dual_support_score(
    left_idx: int,
    right_idx: int,
    neighbors_left: Dict[int, Set[int]],
    neighbors_right: Dict[int, Set[int]],
    matches: set[tuple[int, int]],
    alpha: float = 0.5,
) -> float:
    if not matches:
        return 0.0

    left_to_right = {i: j for i, j in matches}
    first = _iou(
        _project_neighbors(neighbors_left[left_idx], left_to_right), neighbors_right[right_idx]
    )

    second_scores = []
    for li in neighbors_left[left_idx]:
        if li not in left_to_right:
            continue
        rj = left_to_right[li]
        if rj not in neighbors_right[right_idx]:
            continue
        sec = _iou(_project_neighbors(neighbors_left[li], left_to_right), neighbors_right[rj])
        second_scores.append(sec)

    second = sum(second_scores) / len(second_scores) if second_scores else 0.0
    return alpha * first + (1.0 - alpha) * second


def expand_by_dual_support(
    left_count: int,
    right_count: int,
    neighbors_left: Dict[int, Set[int]],
    neighbors_right: Dict[int, Set[int]],
    seed_matches: list[tuple[int, int]],
    support_threshold: float,
    max_rounds: int = 5,
) -> list[tuple[int, int]]:
    matches = set(seed_matches)

    for _ in range(max_rounds):
        used_left = {i for i, _ in matches}
        used_right = {j for _, j in matches}

        candidates: list[tuple[float, int, int]] = []
        for i in range(left_count):
            if i in used_left:
                continue
            for j in range(right_count):
                if j in used_right:
                    continue
                score = dual_support_score(i, j, neighbors_left, neighbors_right, matches)
                if score >= support_threshold:
                    candidates.append((score, i, j))

        if not candidates:
            break

        candidates.sort(reverse=True, key=lambda x: x[0])
        new_pairs = []
        seen_left, seen_right = set(), set()
        for _, i, j in candidates:
            if i in seen_left or j in seen_right:
                continue
            new_pairs.append((i, j))
            seen_left.add(i)
            seen_right.add(j)

        if not new_pairs:
            break
        matches.update(new_pairs)

    return sorted(matches)
