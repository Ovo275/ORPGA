import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma


VERSION = "TMM_2D"

CONFIG = dict(
    max_iterations=300,
    relative_mean_shape_tol=1e-3,
    nu_initial=3.0,
    model_size="max_observed_view_cardinality",
    degrees_of_freedom_initial_bracket=[0.1, 100.0],
    native_output="shared mean, per-view similarities, soft point-to-component posteriors",
    readout="project inherited partial per-view LAP posterior>0.5, no extra pair synchronizer",
)


class StructuralInapplicable(ValueError):
    pass


def mean_update(observed, weights, scales, rotations, translations, ncomponents):
    """Mean stationary point of Appendix A Eq. (19d) under shared variance."""
    den = np.zeros(ncomponents)
    num = np.zeros((ncomponents, 2))
    for x, w, s, r, t in zip(observed, weights, scales, rotations, translations):
        den += s * s * w.sum(axis=0)
        num += s * w.T @ ((x - t) @ r)
    return num / np.maximum(den[:, None], 1e-12)


def solve_degrees_of_freedom(c):
    """Stationary point of MedIA Eq. (8); previous-iteration posterior stays fixed."""
    offset = 1.0 + float(c)
    if not np.isfinite(offset) or offset >= 0:
        raise FloatingPointError(
            "Degree-of-freedom stationary point is not finite at machine precision"
        )

    def derivative_term(value):
        z = value / 2
        if z > 1e5:
            # log(z) - digamma(z), retaining the small positive term.
            log_minus_psi = 0.5 / z + (1.0 / 12 - 1.0 / (120 * z * z)) / (z * z)
        else:
            log_minus_psi = np.log(z) - digamma(z)
        return log_minus_psi + offset

    lo, hi = CONFIG["degrees_of_freedom_initial_bracket"]
    while derivative_term(lo) < 0:
        lo /= 2
        if lo == 0:
            raise FloatingPointError("Degree-of-freedom root below representable range")
    while derivative_term(hi) > 0:
        hi *= 2
        if not np.isfinite(hi):
            raise FloatingPointError("Degree-of-freedom root above representable range")
    return float(brentq(derivative_term, lo, hi, xtol=min(1e-6, 1e-5 * lo)))


def fit_native(points, seed, core):
    centers = [x.mean(axis=0) if len(x) else np.zeros(2) for x in points]
    radii = [
        float(np.sqrt(np.mean(np.sum((x - c) ** 2, axis=1))))
        for x, c in zip(points, centers)
        if len(x)
    ]
    if len(radii) < 2:
        raise StructuralInapplicable("fewer than two observed shapes for group-wise registration")
    positive = [r for r in radii if r > 0.0]
    if not positive:
        raise StructuralInapplicable("all observed shapes have zero internal extent")
    common = float(np.median(radii))
    if common == 0.0:
        common = float(np.median(positive))
    common = max(common, 1e-8)
    data = [(x - c) / common for x, c in zip(points, centers)]
    k = max(map(len, data))
    if k < 2:
        raise StructuralInapplicable("fewer than two observable mixture components")
    allx = np.concatenate([x for x in data if len(x)])
    mu = core["_kmeans"](allx, k, np.random.default_rng(seed))
    sq = ((allx[:, None, :] - mu[None, :, :]) ** 2).sum(axis=2)
    sigma2 = max(float(np.min(sq, axis=1).mean() / 2), 1e-8)
    nu = np.full(k, CONFIG["nu_initial"])
    mix = np.full(k, 1.0 / k)
    scales = np.ones(len(data))
    rotations = np.tile(np.eye(2), (len(data), 1, 1))
    translations = np.zeros((len(data), 2))
    histories = []
    for it in range(CONFIG["max_iterations"]):
        posterior, robust, expected_logu, loglik = core["_tmm_e"](
            data, mu, scales, rotations, translations, sigma2, nu, mix
        )
        W = [p * u for p, u in zip(posterior, robust)]
        for v, (x, w) in enumerate(zip(data, W)):
            if len(x) < 2 or w.sum() < 1e-12:
                continue
            wx, wm, total = w.sum(1), w.sum(0), w.sum()
            dx, dm = wx @ x / total, wm @ mu / total
            xc, mc = x - dx, mu - dm
            a, _, bt = np.linalg.svd(xc.T @ w @ mc)
            correction = np.diag([1.0, np.linalg.det(a @ bt)])
            r = a @ correction @ bt
            den = float(np.sum(wm[:, None] * mc * mc))
            if den <= 1e-12:
                continue
            scale = float(np.trace((xc.T @ w @ mc).T @ r) / den)
            if 1e-6 < scale < 1e6:
                scales[v], rotations[v], translations[v] = scale, r, dx - scale * dm @ r.T
        next_mu = mean_update(data, W, scales, rotations, translations, k)
        dm = float(np.linalg.norm(next_mu - mu) / max(float(np.linalg.norm(mu)), 1e-12))
        mu = next_mu
        sigma2 = max(
            sum(
                float(
                    np.sum(w * ((x[:, None, :] - (s * mu @ r.T + t)[None, :, :]) ** 2).sum(axis=2))
                )
                for x, w, s, r, t in zip(data, W, scales, rotations, translations)
            )
            / (2 * len(allx)),
            1e-10,
        )
        mass = sum((p.sum(0) for p in posterior), np.zeros(k))
        if np.any(mass <= 0) or not np.isfinite(mass).all():
            raise FloatingPointError("A mixture component has no positive posterior mass")
        mix = mass / mass.sum()
        coef = (
            sum(
                (
                    np.sum(p * (el - u), axis=0)
                    for p, el, u in zip(posterior, expected_logu, robust)
                ),
                np.zeros(k),
            )
            / mass
        )
        for j, value in enumerate(coef):
            nu[j] = solve_degrees_of_freedom(value)
        histories.append((float(loglik), dm))
        if not (np.isfinite(mu).all() and np.isfinite(loglik) and np.isfinite(dm)):
            raise FloatingPointError("nonfinite TMM iteration")
        if dm <= CONFIG["relative_mean_shape_tol"]:
            break
    post, _, _, loglik = core["_tmm_e"](data, mu, scales, rotations, translations, sigma2, nu, mix)
    if not all(np.isfinite(x).all() for x in post):
        raise FloatingPointError("nonfinite TMM correspondence probabilities")
    out = dict(
        mean_shape_normalized=mu.tolist(),
        point_to_component_posteriors=[x.tolist() for x in post],
        coordinate_map="x_original = input_center + input_common_scale*(s*mu@R.T+t)",
        input_centers=[x.tolist() for x in centers],
        input_common_scale=common,
        scales=scales.tolist(),
        rotations=rotations.tolist(),
        translations_normalized=translations.tolist(),
        normalized_sigma2=sigma2,
        nu=nu.tolist(),
        mixture=mix.tolist(),
        log_likelihood=float(loglik),
        likelihood_and_dm_by_iteration=histories,
        iterations=len(histories),
        nu_no_root_held_count=0,
        termination=(
            "NATIVE_MEAN_SHAPE_TOLERANCE"
            if histories[-1][1] <= CONFIG["relative_mean_shape_tol"]
            else "NATIVE_MAX_ITERATIONS"
        ),
    )
    return post, out
