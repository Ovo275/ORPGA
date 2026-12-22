"""Complete partition and maps built from unlabeled 2D point coordinates."""

import numpy as np
from .group_model import prepare, Model
from .search_options import configuration
from .shared_inputs import complete_partition

SCHEMA = "joint_partition_geometry"


def serialize_scores(pair_scores):
    return [
        dict(views=list(k), matrix=np.asarray(v).tolist())
        for k, v in sorted((pair_scores or {}).items())
    ]


def deserialize_scores(state):
    return {tuple(row["views"]): np.asarray(row["matrix"], float) for row in state["pair_scores"]}


def pack(points, groups, A, b, pair_scores, cfg, objective=None, components=None):
    """Latent templates are marginalized: no independently indexed z is required."""
    return dict(
        schema=SCHEMA,
        groups=complete_partition(groups, tuple(map(len, points))),
        shared_A=np.asarray(A, float).tolist(),
        shared_b=np.asarray(b, float).tolist(),
        pair_scores=serialize_scores(pair_scores),
        effective_config=dict(cfg),
        objective=objective,
        objective_components=components,
        normalization_rule="per-view centroid; common median of within-view positive-distance medians",
        template_role="analytically integrated; posterior mean derived per current group, no independent template index",
        input_contract="points_only",
        received_reference_data=False,
    )


def unpack(points, state, cfg, deadline=None):
    if not isinstance(state, dict) or state.get("schema") != SCHEMA:
        raise ValueError("A complete joint_partition_geometry is required")
    sizes = tuple(map(len, points))
    groups = complete_partition(state["groups"], sizes)
    supplied = [tuple(tuple(map(int, node)) for node in g) for g in state["groups"]]
    nodes = [node for g in supplied for node in g]
    if len(nodes) != sum(sizes) or len(set(nodes)) != len(nodes):
        raise ValueError("Shared state must contain each observation exactly once")
    if any(len({v for v, i in g}) != len(g) for g in supplied):
        raise ValueError("Shared state violates view exclusivity")
    if any(v < 0 or v >= len(sizes) or i < 0 or i >= sizes[v] for v, i in nodes):
        raise ValueError("State observation outside current input")
    A = np.asarray(state["shared_A"], float)
    b = np.asarray(state["shared_b"], float)
    if (
        A.shape != (len(sizes), 2, 2)
        or b.shape != (len(sizes), 2)
        or not np.isfinite(A).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Incomplete or nonfinite shared transforms")
    model = Model(prepare(points, deadline, deserialize_scores(state)), configuration(cfg))
    if len(sizes) > 1:
        sv = np.linalg.svd(A[1:], compute_uv=False)
        if np.min(sv) < model.cfg["sv_min"] - 1e-7 or np.max(sv) > model.cfg["sv_max"] + 1e-7:
            raise ValueError("Shared transform outside declared singular-value domain")
    model.set_transforms(A, b)
    return groups, model
