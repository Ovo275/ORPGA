"""Input-only adapter of the verified k-wise core for a view with zero vertices."""

from itertools import combinations
import kwise_solver as native


def project(points):
    order = [i for i, p in enumerate(points) if len(p) > 0]
    if len(order) == len(points):
        raise ValueError("Adapter is only for zero-observation views")
    observed = [points[i] for i in order]
    sizes = list(map(len, observed))
    if len(sizes) < 3 or min(sizes) < 2 or sum(n > min(sizes) for n in sizes) > 2:
        raise ValueError("Remaining full observed problem does not satisfy the verified k=3 domain")
    return observed, order


def solve(points):
    views, ordinals = project(points)
    solution = native.solve(views)
    if solution.get("status") != "VALID":
        raise RuntimeError(str(solution))
    old_groups = solution["groups"]
    mapped = [[[ordinals[k], i] for k, i in g] for g in old_groups]
    full_domain = {(v, i) for v, p in enumerate(points) for i in range(len(p))}
    nodes = [tuple(n) for g in mapped for n in g]
    if set(nodes) != full_domain or len(nodes) != len(full_domain):
        raise ValueError("Restored domain mismatch")
    # Explicit support and Eq. (9) one-to-one marginals for every triple in the full window.
    marginal = []
    for tri in combinations(range(len(points)), 3):
        chosen = [dict(g) for g in mapped if set(tri) <= dict(g).keys()]
        n = [len(points[z]) for z in tri]
        assert len(chosen) == min(n)
        for index in tri:
            assert len({s[index] for s in chosen}) == len(chosen)
        marginal.append(dict(triple=tri, obs=n, matched=len(chosen)))
    return dict(
        method="KWISE_EMPTY_VIEW",
        groups=mapped,
        native_observed=solution,
        original_ordinals=ordinals,
        full_triple_marginals=marginal,
        sizes=list(map(len, points)),
        ground_truth_opened=False,
    )
