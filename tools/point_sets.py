"""Reference preprocessing operations for unlabeled 2D point coordinates.

The distributed experiments start with prepared points. These functions do not
download, recreate or modify a dataset. The manifest records the permutations
explicitly so that callers never need any private file metadata.
"""
import numpy as np
import json, math
from hashlib import sha256
from itertools import combinations
from functools import lru_cache

DETECTOR = dict(
    maxCorners=48, qualityLevel=0.01, minDistance=8, blockSize=7, useHarrisDetector=False
)
PROTOCOL_VERSION = "corner_points_v1"


def detect_points(image_path):
    """Read one independent view; return unlabeled 2D point coordinates and scale metadata."""
    import cv2

    cv2.setNumThreads(1)
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("image decode failed")
    height, width = gray.shape
    new_width = max(1, int(round(width * 640 / max(width, height))))
    new_height = max(1, int(round(height * 640 / max(width, height))))
    interpolation = cv2.INTER_AREA if max(width, height) >= 640 else cv2.INTER_LINEAR
    scaled = cv2.resize(gray, (new_width, new_height), interpolation=interpolation)
    corners = cv2.goodFeaturesToTrack(scaled, **DETECTOR)
    xy = np.empty((0, 2), dtype=float) if corners is None else corners.reshape(-1, 2).astype(float)
    # Pixel coordinates are zero-based. Stable point ordering is independent
    # of H, feature descriptors, match identities and any algorithm output.
    if len(xy):
        xy = xy[np.lexsort((xy[:, 1], xy[:, 0]))]
    scale = np.diag([new_width / width, new_height / height, 1.0])
    return xy, {
        "original_wh": [width, height],
        "scaled_wh": [new_width, new_height],
        "scale_matrix": scale.tolist(),
        "detector": DETECTOR.copy(),
        "opencv_version": cv2.__version__,
        "opencv_threads_observed": cv2.getNumThreads(),
        "zero_based_xy": True,
    }


def project(points, transform, eps=1e-12):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    matrix = np.asarray(transform, dtype=float).reshape(3, 3)
    homogeneous = np.column_stack([points, np.ones(len(points))]) @ matrix.T
    valid = np.all(np.isfinite(homogeneous), axis=1) & (np.abs(homogeneous[:, 2]) > eps)
    result = np.full((len(points), 2), np.nan)
    result[valid] = homogeneous[valid, :2] / homogeneous[valid, 2, None]
    return result, valid


def scaled_homography(H_ref_to_source, H_ref_to_target, S_source, S_target):
    """HPatches H_1_j maps original image 1 into original image j."""
    hs = np.asarray(H_ref_to_source, dtype=float).reshape(3, 3)
    ht = np.asarray(H_ref_to_target, dtype=float).reshape(3, 3)
    ss = np.asarray(S_source, dtype=float).reshape(3, 3)
    st = np.asarray(S_target, dtype=float).reshape(3, 3)
    transform = st @ ht @ np.linalg.inv(hs) @ np.linalg.inv(ss)
    if not np.all(np.isfinite(transform)) or np.linalg.matrix_rank(transform) < 3:
        raise ValueError("singular/nonfinite evaluation homography")
    return (
        transform / transform[2, 2]
        if abs(transform[2, 2]) > 1e-12
        else transform / np.linalg.norm(transform)
    )


def geometric_reference(x_source, x_target, H_source_to_target, threshold=3.0):
    """Evaluation-only maximum-cardinality, minimum-distance partial assignment.

    Eligibility uses symmetric transfer distance max(forward, backward), each in
    its scaled image pixels. Geometrically ambiguous endpoints (degree > 1) are
    excluded before one-to-one assignment; raw candidates/ambiguities/denominators
    are retained. References are pairwise and must not be closed into true groups.
    """
    from scipy.optimize import linear_sum_assignment

    source = np.asarray(x_source, dtype=float).reshape(-1, 2)
    target = np.asarray(x_target, dtype=float).reshape(-1, 2)
    forward, fs = project(source, H_source_to_target)
    backward, bt = project(target, np.linalg.inv(H_source_to_target))
    dist_forward = np.linalg.norm(forward[:, None, :] - target[None, :, :], axis=2)
    dist_backward = np.linalg.norm(source[:, None, :] - backward[None, :, :], axis=2)
    distance = np.maximum(dist_forward, dist_backward)
    eligible = fs[:, None] & bt[None, :] & np.isfinite(distance) & (distance <= threshold)
    source_degree, target_degree = eligible.sum(axis=1), eligible.sum(axis=0)
    ambiguous_source, ambiguous_target = source_degree > 1, target_degree > 1
    unambiguous = eligible & ~ambiguous_source[:, None] & ~ambiguous_target[None, :]
    # With ambiguous endpoints removed, remaining pairs already form a matching.
    # Use the explicit assignment so the frozen one-to-one rule is transparent.
    n, m = eligible.shape
    pairs = []
    if n and m:
        cardinality_reward = (max(n, m) + 1) * (threshold + 1)
        cost = np.zeros((n, m + n), dtype=float)
        cost[:, :m] = cardinality_reward
        cost[:, :m][unambiguous] = distance[unambiguous] - cardinality_reward
        rows, columns = linear_sum_assignment(cost)
        pairs = [[int(i), int(j)] for i, j in zip(rows, columns) if j < m and unambiguous[i, j]]
    return {
        "threshold_pixels": float(threshold),
        "distance": "max forward/backward Euclidean in scaled pixels",
        "pairs": pairs,
        "candidate_edge_count": int(eligible.sum()),
        "ambiguous_source_count": int(ambiguous_source.sum()),
        "ambiguous_target_count": int(ambiguous_target.sum()),
        "ignored_source_indices": np.flatnonzero(ambiguous_source).tolist(),
        "ignored_target_indices": np.flatnonzero(ambiguous_target).tolist(),
        "reference_relation_count": len(pairs),
        "source_count": n,
        "target_count": m,
        "pairwise_reference_only": True,
    }


TAP_VERSION = "tapvid-davis-pkl-8d4ed1b232fd"
CMU_VERSION = "cmu-ia-gm-5d4b8ea5f8bb"
MASK_NAMESPACE = {(CMU_VERSION, "nested_mask"): 0}


def js(obj):
    return json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def stable(*parts):
    return int.from_bytes(sha256(js(parts).encode()).digest()[:8], "little")


def tap_frames(pixels, occluded, ordinal):
    xy = np.asarray(pixels)
    occ = np.asarray(occluded, dtype=bool)
    keep = np.isfinite(xy).all(2) & ~occ
    pairs = []
    for t in range(xy.shape[1]):
        ids = np.random.default_rng(np.random.SeedSequence([2026112101, ordinal, t])).permutation(
            np.flatnonzero(keep[:, t])
        )
        pairs.append((xy[ids, t].tolist(), ids.tolist()))
    return pairs


def cmu_frame(raw, scene, t, wh, condition, seed):
    ordinal = ["house", "hotel"].index(scene)
    version = CMU_VERSION
    ids = np.random.default_rng(np.random.SeedSequence([2026111893, ordinal, t])).permutation(30)
    points = {t: np.asarray(raw, dtype=float)[ids].tolist()}
    labels = {t: ids.tolist()}
    dims = {t: wh}
    if condition == "Original":
        return points[t], labels[t]
    if condition not in (
        "Missing-20%",
        "Missing-40%",
        "Noise-0.5%diag",
        "Noise-1%diag",
        "Clutter-3",
        "Clutter-6",
    ):
        raise ValueError(condition)

    @lru_cache(None)
    def distorted(t, condition, seed):
        p = np.array(points[t])
        ids = np.array(labels[t])
        if condition.startswith("Missing"):
            # Use the same ranking at both missingness levels.
            namespace = MASK_NAMESPACE[(version, "nested_mask")]
            ranking = np.random.default_rng(
                np.random.SeedSequence([seed, ordinal, t, namespace])
            ).permutation(30)
            n = 24 if condition == "Missing-20%" else 18
            keep = np.isin(ids, ranking[:n])
            return p[keep].tolist(), ids[keep].tolist()
        rng = np.random.default_rng(
            stable(
                version,
                scene,
                t,
                seed,
                "independent_noise" if condition.startswith("Noise") else "independent_clutter",
            )
        )
        if condition.startswith("Noise"):
            sigma = 0.005 if condition == "Noise-0.5%diag" else 0.01
            return (
                p + rng.normal(size=p.shape) * math.hypot(*dims[t]) * sigma
            ).tolist(), ids.tolist()
        n = 3 if condition == "Clutter-3" else 6
        fake = rng.uniform([0, 0], dims[t], (6, 2))[:n]
        fids = [-1 - t * 10 - j for j in range(n)]
        # The injected points have no positional marker in the method input.
        a = np.vstack([p, fake])
        b = np.r_[ids, fids]
        sortkeys = np.random.default_rng(stable(version, scene, t, seed, "clutter_order")).random(
            36
        )
        order = np.argsort(sortkeys[: 30 + n])
        return a[order].tolist(), b[order].tolist()

    return distorted(t, condition, int(seed))


def reorder_reference(ref, new_order, old_to_new):
    result = dict(ref)
    if "labels" in ref:
        for key in ("labels", "ignore_mask"):
            original = ref[key]
            assert len(original) == len(new_order)
            assert all(len(src) == len(order) for src, order in zip(original, new_order))
            result[key] = [[src[i] for i in order] for src, order in zip(original, new_order)]
        return result

    def remap(row, a, b):
        r = dict(row)
        left, right = old_to_new[a], old_to_new[b]
        r["pairs"] = [[left[i], right[j]] for i, j in row["pairs"]]
        if "ignored_source_indices" in row:
            r["ignored_source_indices"] = [left[i] for i in row["ignored_source_indices"]]
        if "ignored_target_indices" in row:
            r["ignored_target_indices"] = [right[i] for i in row["ignored_target_indices"]]
        return r

    if "pair_reference" in ref:
        result["pair_reference"] = [remap(row, *row["views"]) for row in ref["pair_reference"]]
    elif "pair_references" in ref:
        result["pair_references"] = {
            threshold: {key: remap(row, *map(int, key.split("_"))) for key, row in mapping.items()}
            for threshold, mapping in ref["pair_references"].items()
        }
    else:
        raise ValueError("Unknown frozen reference schema")
    return result


def apply_point_order(row, points, reference):
    """Reorder a prepared window according to its published manifest entry."""
    orders = json.loads(row["point_order"])
    if len(orders) != len(points):
        raise ValueError("Number of views differs from the index")
    new_order = []
    inverse = []
    for v, xy in enumerate(points):
        perm = orders[v]
        if any(type(i) is not int for i in perm) or sorted(perm) != list(range(len(xy))):
            raise ValueError("Invalid within-view order")
        back = [None] * len(perm)
        for new, old in enumerate(perm):
            back[old] = new
        new_order.append(perm)
        inverse.append(back)
    obs = [[view[i] for i in ps] for view, ps in zip(points, new_order)]
    raw = json.dumps(
        {"points": obs}, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode()
    if sha256(raw).hexdigest() != row["input_hash"]:
        raise ValueError("Reconstructed observation bytes differ from the frozen input")
    return raw, reorder_reference(reference, new_order, inverse)


def corner_window(images, homographies):
    observations = []
    scales = []
    for image in images:
        p, meta = detect_points(image)
        observations.append(p)
        scales.append(np.asarray(meta["scale_matrix"], float))
    blocks = []
    for i, j in combinations(range(len(images)), 2):
        h = scaled_homography(homographies[i], homographies[j], scales[i], scales[j])
        blocks.append(
            dict(geometric_reference(observations[i], observations[j], h, 3.0), views=[i, j])
        )
    return [x.tolist() for x in observations], {"pair_reference": blocks}
