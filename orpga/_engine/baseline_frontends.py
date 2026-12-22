"""Strong and sparse GREEDA initialization from unlabeled 2D point coordinates.

All input evidence is rebuilt from supplied XY. No stored prediction is read.
Strong caches the existing triangle formula; GREEDA uses an explicit sparse
distance-profile candidate adapter and retains native quadratic costs/GM/SWAP.
"""

from itertools import combinations
import importlib, math, time
import numpy as np
from numba import njit
from . import baseline_utils as U


@njit(cache=True)
def triangle_scores_cached(left, left_count, right, right_count):
    """Same cyclic/angle formula as existing calculate_diff_angle, no fastmath."""
    out = np.zeros((len(left_count), len(right_count)))
    for i in range(len(left_count)):
        for j in range(len(right_count)):
            nl, nr = left_count[i], right_count[j]
            turn = min(nl, nr)
            iterations = max(nl, nr)
            if turn == 0:
                continue
            total = 0.0
            for k in range(nl):
                total += left[i, k, 0]
            for k in range(nr):
                total += right[j, k, 0]
            if total <= 0:
                continue
            best = 0.0
            for shift in range(iterations):
                value = 0.0
                for k in range(turn):
                    a = (k + shift) % turn
                    difference = 0.0
                    for d in range(3):
                        difference += abs(left[i, a, d] - right[j, k, d])
                    weight = 1 - math.log(1 + 2.1 * difference / 180.0)
                    value += (left[i, a, 0] + right[j, k, 0]) * weight / total
                if value > best:
                    best = value
            out[i, j] = best
    return out


def strong_modules():
    return (
        importlib.import_module(__package__ + ".topomatch.hybrid_graph_builder"),
        importlib.import_module(__package__ + ".topomatch.triangle_similarity"),
        importlib.import_module(__package__ + ".topomatch.homography_filter"),
        importlib.import_module(__package__ + ".topomatch.support_expand"),
    )


def strong_graph(p, v, builder, tri):
    graph = builder.build_hybrid_graph(
        [dict(id=v * 100000 + i, x=float(x), y=float(y)) for i, (x, y) in enumerate(p)], k=5
    )
    sequences = []
    angles = []
    invalid = 0
    for i in range(len(p)):
        adjacent = tri.get_adjacent_tri(graph["tri"], i) if graph["tri"] is not None else []
        seq = tri.order_tri(graph["tri"], adjacent, i) if adjacent else []
        sequences.append(seq)
        values = []
        for indices in seq:
            try:
                values.append(tri.calculate_angles(*(graph["pos"][k] for k in indices)))
            except (ValueError, ZeroDivisionError):
                invalid += 1
                values = []
                break
        angles.append(values)
    max_degree = max([len(a) for a in angles], default=0)
    array = np.zeros((len(p), max_degree, 3))
    counts = np.asarray(list(map(len, angles)), np.int64)
    for i, a in enumerate(angles):
        if len(a):
            array[i, : len(a)] = a
    return graph, array, counts, invalid


def strong_frontend(points, deadline, seed, checkpoint=None, settings=None):
    settings = {} if settings is None else settings
    start = time.monotonic()
    ps = U.points_only(points)
    sizes = tuple(map(len, ps))
    groups = U.singletons(ps)
    U.emit(
        groups,
        dict(stage="singleton", method="Strong", native_stopping_satisfied=False),
        checkpoint,
    )
    builder, tri, hfilter, support = strong_modules()
    import cv2

    cv2.setNumThreads(1)
    cv2.setRNGSeed(int(seed) % 2147483647)
    graphs = {}
    scores = {}
    pairs = {}
    binary = {}
    details = []
    invalid = 0
    for v, p in enumerate(ps):
        if U.expired(deadline):
            break
        graphs[v] = strong_graph(p, v, builder, tri)
        invalid += graphs[v][3]
    for v, w in combinations(range(len(ps)), 2):
        if U.expired(deadline) or v not in graphs or w not in graphs:
            break
        g, a, ca, _ = graphs[v]
        h, b, cb, _ = graphs[w]
        status = "COMPUTED"
        H = None
        if min(sizes[v], sizes[w]) < 4:
            S = np.zeros((sizes[v], sizes[w]))
            initial = []
            baseline = []
            final = []
            status = "ORIGINAL_STRONG_LT4_EMPTY"
        elif g["tri"] is None or h["tri"] is None or np.any(ca == 0) or np.any(cb == 0):
            S = triangle_scores_cached(a, ca, b, cb)
            initial = []
            baseline = []
            final = []
            status = "UNAVAILABLE_OR_DEGENERATE_TRIANGLE_TOPOLOGY"
        else:
            S = (
                tri.calculate_tri_simi(g, h)
                if settings.get("strong_backend") == "original"
                else triangle_scores_cached(a, ca, b, cb)
            )
            thresholded = np.where(S >= 0.5, S, 0.0)
            initial = hfilter.greedy_one_to_one_from_similarity(thresholded, 0.5)
            try:
                H, baseline, errors, medium = hfilter.select_baseline_by_homography(
                    ps[v].astype(np.float32), ps[w].astype(np.float32), initial, 8.0, 40.0
                )
            except np.linalg.LinAlgError:
                H = None
                baseline = []
                medium = []
                status = "SINGULAR_HOMOGRAPHY_UNAVAILABLE"
            seeds = baseline.copy()
            if H is not None and medium:
                seeds.extend(medium)
            final = support.expand_by_dual_support(
                sizes[v],
                sizes[w],
                {int(i): set(map(int, g["graph"].neighbors(i))) for i in g["graph"].nodes()},
                {int(i): set(map(int, h["graph"].neighbors(i))) for i in h["graph"].nodes()},
                seeds,
                0.45,
            )
        scores[v, w] = S
        pairs[v, w] = final
        B = np.zeros_like(S)
        for i, j in final:
            B[i, j] = 1.0
        binary[v, w] = B
        groups, skipped = U.lift(pairs, binary, sizes)
        details.append(
            dict(
                views=[v, w],
                status=status,
                initial_pairs=len(initial),
                baseline_pairs=len(baseline),
                final_pairs=len(final),
                homography_available=H is not None,
            )
        )
        U.emit(
            groups,
            dict(
                stage="strong_pair_complete",
                method="Strong",
                pairs_completed=len(pairs),
                native_stopping_satisfied=False,
                elapsed=time.monotonic() - start,
            ),
            checkpoint,
        )
    done = len(pairs) == len(ps) * (len(ps) - 1) // 2
    diag = dict(
        method="Strong_current_points",
        status="COMPUTED" if done else "BUDGET_STOPPED_WITH_LEGAL_INCUMBENT",
        native_stopping_satisfied=done,
        pair_scores=scores,
        pair_seed_matches=pairs,
        group_pair_matches=U.pair_projection(groups),
        pair_details=details,
        score_definition="Existing Strong cyclic triangle-angle similarity, expected range[0,1], no pairwise max normalization; raw scores returned for proposals",
        score_range=[0.0, 1.0],
        lift_definition="Strong adapter with binary final-pair weights then confidence/index ordered view-disjoint lift",
        source=str(U.STRONG),
        backend=settings.get("strong_backend", "cached_exact_formula"),

        domain_extensions="No triangles/invalid triangles/singular H give explicitly unavailable topology/geometry; no observations removed",
        invalid_triangle_count=invalid,
        graph_or_evidence_preprocessing_included=True,
        point_count_before=list(sizes),
        point_count_after=list(sizes),
        seconds=time.monotonic() - start,
        information="unlabeled 2D point coordinates",
    )
    return groups, diag


def sparse_pair_terms(
    left,
    right,
    mask,
    score,
    assignment_constant=0.0,
    profile_unary_weight=0.0,
    quadratic_weight=1.0,
):
    E, D = left[:2]
    F, H = right[:2]
    n, m = mask.shape
    ij = np.argwhere(mask)
    index = np.full((n, m), -1, np.int64)
    for a, (i, j) in enumerate(ij):
        index[i, j] = a
    x = D[E]
    y = H[F]
    maximum = (
        max(abs(float(x.min()) - float(y.max())), abs(float(x.max()) - float(y.min())))
        if len(x) and len(y)
        else 0.0
    )
    tol = 1e-12 * max(1.0, float(x.max()) if len(x) else 0.0, float(y.max()) if len(y) else 0.0)
    neighbors = [np.flatnonzero(E[i]) for i in range(n)]
    neighbors2 = [np.flatnonzero(F[j]) for j in range(m)]
    edges = []
    for a, (i, j) in enumerate(ij):
        for k in neighbors[i]:
            for l in neighbors2[j]:
                b = int(index[k, l])
                if b <= a:
                    continue
                value = (
                    1.0
                    if maximum <= tol
                    else math.exp(-abs(float(D[i, k] - H[j, l])) / (0.1 * maximum))
                )
                edges.append((a, b, -4.0 * quadratic_weight * value))
    unary = np.asarray(
        [assignment_constant + profile_unary_weight * (0.5 - score[i, j]) for i, j in ij]
    )
    return ij, unary, edges, maximum


def greeda_frontend(points, deadline, seed, checkpoint=None, settings=None):
    settings = {} if settings is None else settings
    start = time.monotonic()
    ps = U.points_only(points)
    sizes = tuple(map(len, ps))
    groups = U.singletons(ps)
    U.emit(
        groups,
        dict(
            stage="singleton",
            method="GREEDA",
            requested_level="EXHAUSTIVE",
            native_stopping_satisfied=False,
        ),
        checkpoint,
    )
    scores, sd = U.profile_scores(ps, deadline, seed)
    expected = len(ps) * (len(ps) - 1) // 2
    phase = "profile_evidence"
    history = []

    def result(status, stopping=False, extra=None):
        return groups, dict(
            method="GREEDA113_sparse_profile_QAP_points",
            status=status,
            native_stopping_satisfied=stopping,
            requested_level="EXHAUSTIVE",
            last_completed_phase=phase,
            phases=history,
            pair_scores=scores,
            pair_seed_matches=U.pair_projection(groups),
            **sd,
            source=str(U.GREEDA),
            candidate_topk=int(settings.get("candidate_topk", 8)),
            graph_order=settings.get("graph_order", "sequential"),
            graph_order_identity="Official supported order control; native wrapper default=random; actual order recorded",
            cost_definition="Selected-support restriction of -2 sum xTKx: diagonal0, undirected quadratic entries-4K; optional declared unary constants",
            assignment_constant=float(settings.get("assignment_constant", 0.0)),
            profile_unary_weight=float(settings.get("profile_unary_weight", 0.0)),
            quadratic_weight=float(settings.get("quadratic_weight", 1.0)),
            candidate_adapter="Bidirectional top-k9-quantile XY-profile candidates; no point deletion; unsupported assignment pairs forbidden to native sparse solver",
            graph_or_evidence_preprocessing_included=True,
            point_count_before=list(sizes),
            point_count_after=list(sizes),
            seconds=time.monotonic() - start,
            information="unlabeled 2D point coordinates",
            **({} if extra is None else extra),
        )

    if len(scores) != expected or U.expired(deadline):
        return result("BUDGET_STOPPED_WITH_LEGAL_INCUMBENT")
    if len(ps) < 2 or not sum(sizes):
        return result("NO_ASSOCIATION_DOMAIN", True)
    graphs = [U.graph(p) for p in ps]
    lib = U.load_greeda()
    lib.omp_set_num_threads(1)
    lib.QAPSolver.libmpopt_seed = int(seed) % 2147483647
    native_graphs = [lib.Graph(v, n) for v, n in enumerate(sizes)]
    model = lib.MgmModel()
    terms = {}
    counts = []
    for v, w in combinations(range(len(ps)), 2):
        if U.expired(deadline):
            return result("BUDGET_STOPPED_MODEL_BUILD")
        mask = U.candidates(scores[v, w], int(settings.get("candidate_topk", 8)))
        ij, unary, edges, maximum = sparse_pair_terms(
            graphs[v],
            graphs[w],
            mask,
            scores[v, w],
            float(settings.get("assignment_constant", 0.0)),
            float(settings.get("profile_unary_weight", 0.0)),
            float(settings.get("quadratic_weight", 1.0)),
        )
        gm = lib.GmModel(native_graphs[v], native_graphs[w], len(ij), len(edges))
        for (i, j), cost in zip(ij, unary):
            gm.add_assignment(int(i), int(j), float(cost))
        for a, b, cost in edges:
            gm.add_edge(int(a), int(b), float(cost))
        model.add_model(gm)
        terms[v, w] = (ij, unary, edges)
        counts.append(
            dict(
                views=[v, w],
                assignments=len(ij),
                quadratic_edges=len(edges),
                all_assignments=sizes[v] * sizes[w],
                kernel_maximum=maximum,
            )
        )
    phase = "model_built"
    qap = lib.QAPSolver
    native_settings = dict(
        batch_size=int(qap.default_run_settings.batch_size),
        greedy_generations=int(qap.default_run_settings.greedy_generations),
        stopping_p=float(qap.default_stopping_criteria.p),
        stopping_k=int(qap.default_stopping_criteria.k),
        max_batches=int(qap.default_stopping_criteria.max_batches),
        qap_seed=int(qap.libmpopt_seed),
    )
    extra = dict(
        pair_model_sizes=counts,
        native_qap_settings=native_settings,
        graph_diagnostics=[g[2] for g in graphs],
    )
    if U.expired(deadline):
        return result("BUDGET_STOPPED_MODEL_BUILD", extra=extra)
    generator = lib.SequentialGenerator(model)
    ordering = (
        lib.MgmGenerator.matching_order.random
        if settings.get("graph_order") == "random"
        else lib.MgmGenerator.matching_order.sequential
    )
    order = generator.init(ordering)
    solution = generator.generate()

    def capture(stage, improved=None):
        nonlocal groups, phase
        groups = U.complete(
            [tuple((int(v), int(i)) for v, i in clique.items()) for clique in solution.cliques()],
            sizes,
        )
        phase = stage
        value = float(solution.evaluate())
        entry = dict(stage=stage, native_cost=value, elapsed=time.monotonic() - start)
        if improved is not None:
            entry["improved"] = bool(improved)
        history.append(entry)
        U.emit(
            groups,
            dict(
                method="GREEDA113_sparse_profile_QAP_points",
                stage=stage,
                native_cost=value,
                requested_level="EXHAUSTIVE",
                native_stopping_satisfied=False,
                actual_graph_order=list(map(int, order)),
                elapsed=time.monotonic() - start,
            ),
            checkpoint,
        )

    capture("construct")
    if U.expired(deadline):
        return result("BUDGET_STOPPED_WITH_LEGAL_INCUMBENT", extra=extra)
    gm_search = lib.GMLocalSearcher(model, order)
    capture_improved = gm_search.search(solution)
    capture("GM_LS", capture_improved)
    if U.expired(deadline):
        return result("BUDGET_STOPPED_WITH_LEGAL_INCUMBENT", extra=extra)
    swap = lib.SwapLocalSearcher(model)
    native_stop = False
    while not U.expired(deadline):
        improved = swap.search(solution)
        capture("SWAP_LS", improved)
        if not improved:
            native_stop = True
            break
        if U.expired(deadline):
            break
        improved = gm_search.search(solution)
        capture("GM_LS", improved)
        if not improved:
            native_stop = True
            break
    selected_pairs = U.pair_projection(groups)
    direct = 0.0
    for key, (ij, unary, edges) in terms.items():
        selected = set(selected_pairs.get(key, ()))
        selected_ids = {a for a, node in enumerate(ij) if tuple(map(int, node)) in selected}
        direct += sum(float(unary[a]) for a in selected_ids) + sum(
            cost for a, b, cost in edges if a in selected_ids and b in selected_ids
        )
    native = float(solution.evaluate())
    error = abs(direct - native)
    if error > 1e-7 * max(1.0, abs(native)):
        raise ArithmeticError("Sparse GREEDA cost mapping mismatch")
    extra.update(
        native_cost=native,
        independent_cost=direct,
        cost_mapping_error=error,
        actual_graph_order=list(map(int, order)),
    )
    return result(
        "NATIVE_EXHAUSTIVE_STOP" if native_stop else "BUDGET_STOPPED_WITH_LEGAL_INCUMBENT",
        native_stop,
        extra,
    )


def frontend(
    points, name="Strong", deadline=float("inf"), seed=0, initial=None, checkpoint=None, config=None
):
    if initial is not None:
        raise ValueError(
            "Frontend constructs its own coordinate-only seed; pass initial only to downstream model"
        )
    if name.lower() in ["strong", "strongdsm"]:
        return strong_frontend(points, deadline, seed, checkpoint, config)
    if name.lower() in ["greeda", "greeda113"]:
        return greeda_frontend(points, deadline, seed, checkpoint, config)
    raise ValueError(f"Unknown frontend {name}")
