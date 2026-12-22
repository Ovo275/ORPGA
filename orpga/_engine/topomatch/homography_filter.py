from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def greedy_one_to_one_from_similarity(
    similarity: np.ndarray, min_score: float
) -> list[tuple[int, int]]:
    if similarity.size == 0:
        return []

    cost = -similarity.copy()
    row_ind, col_ind = linear_sum_assignment(cost)
    pairs: list[tuple[int, int]] = []
    for r, c in zip(row_ind, col_ind):
        if similarity[r, c] >= min_score:
            pairs.append((int(r), int(c)))
    return pairs


def _isotropic_normalize(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Hartley-style isotropic normalization:
    - translate centroid to origin
    - scale so mean distance to origin is sqrt(2)
    Returns normalized points and transform T (3x3), where x_norm = T x.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return pts.copy(), np.eye(3, dtype=np.float64)

    centroid = np.mean(pts, axis=0)
    centered = pts - centroid
    mean_dist = float(np.mean(np.linalg.norm(centered, axis=1)))
    scale = np.sqrt(2.0) / max(mean_dist, 1e-12)

    T = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
    # pts_norm_h = (T @ pts_h.T).T
    # pts_norm = pts_norm_h[:, :2] / np.maximum(pts_norm_h[:, 2:3], 1e-12)
    return centered.astype(np.float64), T


def estimate_homography(
    points1: np.ndarray, points2: np.ndarray, pairs: list[tuple[int, int]]
) -> np.ndarray | None:
    if len(pairs) < 4:
        return None

    src = np.array([points1[i] for i, _ in pairs], dtype=np.float64)
    dst = np.array([points2[j] for _, j in pairs], dtype=np.float64)

    H, _ = cv2.findHomography(
        src.reshape(-1, 1, 2).astype(np.float32),
        dst.reshape(-1, 1, 2).astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=4.0,
    )
    if H is None:
        return None

    # Denormalize: x2 = T2^{-1} H_norm T1 x1
    # H = np.linalg.inv(T2) @ H @ T1
    # H = H / max(H[2, 2], 1e-12)
    return H.astype(np.float64)


def reprojection_error_bidirectional(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> float:
    src_h = np.array([src[0], src[1], 1.0], dtype=np.float64)
    dst_h = np.array([dst[0], dst[1], 1.0], dtype=np.float64)

    dst_pred = H @ src_h
    dst_pred = dst_pred[:2] / max(dst_pred[2], 1e-12)

    H_inv = np.linalg.inv(H)
    src_pred = H_inv @ dst_h
    src_pred = src_pred[:2] / max(src_pred[2], 1e-12)

    return float(np.linalg.norm(dst_pred - dst) + np.linalg.norm(src_pred - src))


def select_baseline_by_homography(
    points1: np.ndarray,
    points2: np.ndarray,
    pairs: list[tuple[int, int]],
    low_error: float,
    high_error: float,
) -> tuple[
    np.ndarray | None, list[tuple[int, int]], dict[tuple[int, int], float], list[tuple[int, int]]
]:

    pts1_norm, T1 = _isotropic_normalize(points1)
    pts2_norm, T2 = _isotropic_normalize(points2)
    H = estimate_homography(pts1_norm, pts2_norm, pairs)
    if H is None:
        return None, [], {}, pairs

    baseline: list[tuple[int, int]] = []
    remaining: list[tuple[int, int]] = []
    errors: dict[tuple[int, int], float] = {}

    for pair in pairs:
        i, j = pair
        err = reprojection_error_bidirectional(H, pts1_norm[i], pts2_norm[j])
        errors[pair] = err
        if err <= low_error:
            baseline.append(pair)
        elif err <= high_error:
            remaining.append(pair)

    return H, baseline, errors, remaining
