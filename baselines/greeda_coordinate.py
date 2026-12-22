from itertools import combinations
import numpy as np
from scipy.spatial import Delaunay


def edge_list(x):
    x = np.asarray(x, dtype=float).reshape(-1, 2)
    if len(x) < 3 or not np.isfinite(x).all() or len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Delaunay input requires three distinct finite points without duplicates")
    triangles = Delaunay(x).simplices
    edges = np.unique(
        np.sort(
            np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [0, 2]]]),
            axis=1,
        ),
        axis=0,
    )
    if len(np.unique(edges)) != len(x):
        raise ValueError("Delaunay omitted an observation")
    return edges, np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)


def write_costs(points, path):
    graphs = [edge_list(p) for p in points]
    with path.open("w", encoding="ascii", newline="\n") as out:
        for a, b in combinations(range(len(points)), 2):
            ea, la = graphs[a]
            eb, lb = graphs[b]
            delta = np.abs(la[:, None] - lb)
            scale = delta.max()
            if scale == 0:
                raise ValueError("Paper affinity denominator is zero")
            cost = -np.exp(-delta / (0.1 * scale))
            n, m = len(points[a]), len(points[b])
            out.write(f"gm {a} {b}\np {n} {m} {n*m} {2*len(ea)*len(eb)}\n")
            out.writelines(f"a {i*m+j} {i} {j} 0\n" for i in range(n) for j in range(m))
            for (i, j), row in zip(ea.tolist(), cost):
                for (k, l), value in zip(eb.tolist(), row):
                    out.write(f"e {i*m+k} {j*m+l} {value:.17g}\ne {i*m+l} {j*m+k} {value:.17g}\n")


def greeda(dd):
    import pylibmgm as mgm

    mgm.omp_set_num_threads(1)
    cfg, stop = mgm.RunSettings(), mgm.StoppingCriteria()
    cfg.batch_size = cfg.greedy_generations = stop.max_batches = 10
    stop.k = 100000
    mgm.QAPSolver.default_run_settings = cfg
    mgm.QAPSolver.default_stopping_criteria = stop
    mgm.QAPSolver.libmpopt_seed = 42
    model = mgm.io.parse_dd_file(dd)
    # Same calls and stop condition as 1.1.3 solve_mgm(EXHAUSTIVE); expose the drawn order.
    gen = mgm.SequentialGenerator(model)
    order = gen.init(mgm.MgmGenerator.matching_order.random)
    solution = gen.generate()
    local = mgm.GMLocalSearcher(model, order)
    local.search(solution)
    swap = mgm.SwapLocalSearcher(model)
    while swap.search(solution) and local.search(solution):
        pass
    groups = [sorted(g.items()) for g in solution.cliques()]
    return groups, {
        "native_objective": solution.evaluate(),
        "native_random_order": order,
        "mpopt_seed": 42,
        "construction_rng": "C++ std::random_device; no public seed setter",
        "qpbo_rng": "native implementation",
        "pylibmgm": "1.1.3",
    }
