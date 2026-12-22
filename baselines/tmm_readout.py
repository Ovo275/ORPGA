import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import digamma, gammaln, logsumexp


def _validate(groups, points):
    nodes = [tuple(n) for g in groups for n in g]
    expected = {(v, i) for v, p in enumerate(points) for i in range(len(p))}
    assert len(nodes) == len(expected) and set(nodes) == expected
    assert all(len({n[0] for n in g}) == len(g) for g in groups)


def _partial_assignment(p, threshold):
    """Rows=observations, columns=other observations/components; own dummy."""
    n, m = p.shape
    if not n or not m:
        return []
    reward = np.concatenate((p - float(threshold), np.zeros((n, n))), axis=1)
    rr, cc = linear_sum_assignment(-reward)
    return [
        (int(i), int(j), float(p[i, j])) for i, j in zip(rr, cc) if j < m and p[i, j] > threshold
    ]


def _kmeans(data, k, rng):
    # Point-only kmeans++ initialization; no task identities or true cluster count.
    centers = [data[int(rng.integers(len(data)))].copy()]
    dd = np.sum((data - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        idx = (
            int(rng.choice(len(data), p=dd / dd.sum()))
            if dd.sum() > 1e-15
            else int(rng.integers(len(data)))
        )
        centers.append(data[idx].copy())
        dd = np.minimum(dd, np.sum((data - centers[-1]) ** 2, axis=1))
    centers = np.array(centers)
    for _ in range(20):
        lab = np.argmin(np.sum((data[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1)
        update = np.array(
            [data[lab == j].mean(0) if np.any(lab == j) else centers[j] for j in range(k)]
        )
        if np.max(np.abs(update - centers)) < 1e-8:
            break
        centers = update
    return centers


def _tmm_e(data, mu, scales, rotations, translations, sigma2, nu, mix):
    posterior, weights, logu = [], [], []
    likelihood = 0.0
    for x, s, r, t in zip(data, scales, rotations, translations):
        prediction = s * mu @ r.T + t
        delta = np.sum((x[:, None, :] - prediction[None, :, :]) ** 2, axis=2) / sigma2
        logdensity = (
            gammaln((nu + 2) / 2)
            - gammaln(nu / 2)
            - np.log(np.pi * nu * sigma2)
            - (nu + 2) / 2 * np.log1p(delta / nu)
        )
        lp = logdensity + np.log(np.maximum(mix, 1e-300))
        norm = logsumexp(lp, axis=1)
        p = np.exp(lp - norm[:, None])
        u = (nu + 2) / (nu + delta)
        posterior.append(p)
        weights.append(u)
        logu.append(digamma((nu + 2) / 2) - np.log((nu + delta) / 2))
        likelihood += float(norm.sum())
    return posterior, weights, logu, likelihood


def _tmm_decode(points, probabilities, threshold):
    slots = {}
    used = set()
    for v, p in enumerate(probabilities):
        for i, j, value in _partial_assignment(p, threshold):
            slots.setdefault(j, []).append((v, i))
            used.add((v, i))
    groups = list(slots.values())
    groups += [[(v, i)] for v, p in enumerate(points) for i in range(len(p)) if (v, i) not in used]
    return sorted([sorted(g) for g in groups], key=lambda g: g[0])
