"""Independent coordinate-only matching routines for initialization."""

import ast, inspect, time
from itertools import combinations
import numpy as np
from scipy.sparse import coo_matrix
from . import baseline_utils as U


def dense_evidence(ps, deadline, settings):
    nm = U.load_nm()
    sizes = tuple(map(len, ps))
    bytes_needed = 8 * sum((sizes[v] * sizes[w]) ** 2 for v, w in combinations(range(len(ps)), 2))
    cap = int(settings.get("dense_memory_cap_bytes", 512 * 1024**2))
    if bytes_needed > cap:
        raise U.BaselineUnsupported(
            f"Dense NMGM K requires {bytes_needed} bytes, above declared {cap} byte limit; no point subsampling"
        )
    if any(n == 0 for n in sizes):
        raise U.BaselineUnsupported(
            "Independent NMGM Eq20 adapter does not support empty views; no observations removed"
        )
    graphs = [U.graph(p) for p in ps]
    K = {}
    records = []
    for v, w in combinations(range(len(ps)), 2):
        if U.expired(deadline):
            return None, dict(
                dense_bytes=bytes_needed,
                graph_diagnostics=[g[2] for g in graphs],
                pairs_completed=len(K),
            )
        E, D, _ = graphs[v]
        F, H, _ = graphs[w]
        n, m = sizes[v], sizes[w]
        i, j = np.nonzero(E)
        k, l = np.nonzero(F)
        diff = np.abs(D[i, j, None] - H[k, l][None, :])
        maximum = float(diff.max(initial=0))
        tol = 1e-12 * max(1.0, float(D[i, j].max(initial=0)), float(H[k, l].max(initial=0)))
        val = np.ones_like(diff) if maximum <= tol else np.exp(-diff / (0.1 * maximum))
        rows = (i[:, None] * m + k[None, :]).ravel()
        cols = (j[:, None] * m + l[None, :]).ravel()
        matrix = coo_matrix((val.ravel(), (rows, cols)), shape=(n * m, n * m)).tocsr()
        K[v, w] = matrix.toarray()
        records.append(dict(views=[v, w], kernel_maximum=maximum, nonzero=matrix.nnz))
    return nm.Evidence(
        sizes,
        [(e, d) for e, d, _ in graphs],
        K,
        "paper_delaunay_zero_unary_low_rank_domain_extension",
    ), dict(dense_bytes=bytes_needed, graph_diagnostics=[g[2] for g in graphs], pairs=records)


def instrument_nm_flow(nm, deadline, checkpoint):
    """Observational checkpoints and absolute timeout only; source file unchanged."""
    tree = ast.parse(inspect.getsource(nm.full_flow))
    function = tree.body[0]
    function.name = "budget_full_flow"

    class Instrument(ast.NodeTransformer):
        def visit_If(self, node):
            node = self.generic_visit(node)
            if ast.unparse(node.test) == "time.perf_counter() - start > config['case_seconds']":
                node.test = ast.parse("_expired(_deadline)", mode="eval").body
            return node

        def visit_Expr(self, node):
            node = self.generic_visit(node)
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and isinstance(node.value.func.value, ast.Name)
                and node.value.func.value.id == "history"
                and node.value.func.attr == "append"
            ):
                return [
                    node,
                    ast.parse(
                        "_emit(groups,dict(method='NMGM_independent_body',stage=history[-1]['stage'],objective=objective,native_stopping_satisfied=False),_checkpoint)"
                    ).body[0],
                ]
            return node

    tree = ast.fix_missing_locations(Instrument().visit(tree))
    scope = dict(
        nm.__dict__, _deadline=deadline, _expired=U.expired, _emit=U.emit, _checkpoint=checkpoint
    )
    exec(compile(tree, "budgeted_nmgm", "exec"), scope)
    return scope["budget_full_flow"]


def nmgm_predict(points, settings, deadline, seed, checkpoint):
    start = time.monotonic()
    ps = U.points_only(points)
    groups = U.singletons(ps)
    U.emit(
        groups,
        dict(method="NMGM_independent_body", stage="singleton", native_stopping_satisfied=False),
        checkpoint,
    )
    evidence, ed = dense_evidence(ps, deadline, settings)
    common = dict(
        method="NMGM_independent_body_points",
        identity="Independent formula/body reproduction, NOT author code",
        source="nmgm_core.py",
        information="unlabeled 2D point coordinates",
        graph_or_evidence_preprocessing_included=True,
        point_count_before=list(map(len, ps)),
        point_count_after=list(map(len, ps)),
        evidence=ed,
        initialization="all singleton universe; uniform positive Eq20 per block",
    )
    if evidence is None:
        return groups, dict(
            common,
            status="BUDGET_STOPPED_EVIDENCE",
            native_stopping_satisfied=False,
            seconds=time.monotonic() - start,
        )
    config = dict(
        objective="normalized",
        alpha0=1.0,
        alpha_step=0.9,
        continuous_max_iter=200,
        continuous_relative_tolerance=1e-8,
        division_floor=1e-12,
        max_outer_rounds=20,
        max_inner_passes=30,
        maxima_rule="union",
        private_soft="rowmax",
        merge_rule="paper_no_objective_gate",
        accept_tolerance=1e-10,
        case_seconds=max(0.0, deadline - time.monotonic()),
    )
    for key in ["maxima_rule", "private_soft"]:
        if key in settings:
            config[key] = settings[key]
    nm = U.load_nm()
    flow = instrument_nm_flow(nm, deadline, checkpoint)
    groups, diag = flow(evidence, config)
    native = diag["status"] in [
        "NO_FEASIBLE_MERGE",
        "MERGE_PARTITION_UNCHANGED",
        "REPEATED_PARTITION_SAFEGUARD",
    ]
    groups = U.complete(groups, tuple(map(len, ps)))
    diag.update(
        common,
        settings=config,
        native_stopping_satisfied=native,
        seconds=time.monotonic() - start,
        budget_instrumentation="Absolute end-to-end deadline replacing internal relative clock; checkpoint after each existing history append; no update/merge rule changed",
    )
    return groups, diag


def predict(points, config, deadline=float("inf"), seed=0, initial=None, checkpoint=None):
    settings = dict(config) if isinstance(config, dict) else {"method": str(config)}
    method = settings.get("method", "Strong")
    key = method.lower()
    if initial is not None:
        raise ValueError(
            "External baselines generate native initialization; no cached initial partitions accepted"
        )
    if key.startswith("nmgm"):
        try:
            return nmgm_predict(points, settings, deadline, seed, checkpoint)
        except U.BaselineUnsupported as exc:
            # Controller requires a legal placeholder before discarding unsupported
            # outputs. This is never scored as an all-singleton prediction.
            return U.singletons(points), dict(
                status="UNSUPPORTED_INPUT",
                unsupported=True,
                reason=str(exc),
                method="NMGM_independent_body_points",
                native_stopping_satisfied=False,
                groups_placeholder_only=True,
            )

    raise ValueError("Only the NMGM initialization is supported here")
