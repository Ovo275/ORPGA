from __future__ import annotations

import math
from typing import Any

import networkx as nx
import numpy as np
from scipy.spatial import Delaunay, QhullError


def _coords_from_points(points: list[dict[str, Any]]) -> np.ndarray:
    return np.array([[float(point["x"]), float(point["y"])] for point in points], dtype=np.float64)


def _edge_key(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def _distance(coords: np.ndarray, u: int, v: int) -> float:
    return float(np.linalg.norm(coords[u] - coords[v]))


def _build_knn_edges(coords: np.ndarray, k: int) -> tuple[set[tuple[int, int]], dict[int, float]]:
    n = int(coords.shape[0])
    if n == 0:
        return set(), {}

    effective_k = min(max(int(k), 0), max(n - 1, 0))
    local_edges: set[tuple[int, int]] = set()
    local_scale: dict[int, float] = {i: 0.0 for i in range(n)}
    if effective_k == 0:
        return local_edges, local_scale

    diff = coords[:, None, :] - coords[None, :, :]
    distances = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(distances, np.inf)

    for i in range(n):
        neighbor_order = np.argsort(distances[i])[:effective_k]
        finite_neighbors = [int(j) for j in neighbor_order if np.isfinite(distances[i, j])]
        if not finite_neighbors:
            continue
        local_scale[i] = float(max(distances[i, j] for j in finite_neighbors))
        for j in finite_neighbors:
            local_edges.add(_edge_key(i, j))

    return local_edges, local_scale


def _build_delaunay_edges(coords: np.ndarray) -> tuple[set[tuple[int, int]], Delaunay | None]:
    if coords.shape[0] < 3:
        return set(), None

    try:
        tri = Delaunay(coords)
    except QhullError:
        return set(), None

    edges: set[tuple[int, int]] = set()
    for simplex in tri.simplices:
        a, b, c = (int(simplex[0]), int(simplex[1]), int(simplex[2]))
        edges.add(_edge_key(a, b))
        edges.add(_edge_key(b, c))
        edges.add(_edge_key(a, c))
    return edges, tri


def build_hybrid_graph(points: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
    """Build kNN local edges plus sparse long Delaunay global edges.

    Local scale of a node is the distance to its farthest retained kNN neighbor.
    A Delaunay edge is retained as a global edge only when its length is larger
    than both endpoint local scales.
    """
    coords = _coords_from_points(points)
    n = int(coords.shape[0])
    local_edges, local_scale = _build_knn_edges(coords, k)
    delaunay_edges, simplices = _build_delaunay_edges(coords)

    global_edges: set[tuple[int, int]] = set()
    rejected_delaunay_edges: set[tuple[int, int]] = set()
    for u, v in delaunay_edges:
        length = _distance(coords, u, v)
        if length > local_scale.get(u, 0.0) and length > local_scale.get(v, 0.0):
            global_edges.add((u, v))
        else:
            rejected_delaunay_edges.add((u, v))

    graph = nx.Graph()
    pos: dict[int, tuple[float, float]] = {}
    labels: dict[int, int] = {}
    index: dict[int, int] = {}
    for i, point in enumerate(points):
        pos[i] = (float(point["x"]), float(point["y"]))
        labels[i] = int(point["id"])
        index[int(point["id"])] = i
        graph.add_node(i, label=labels[i], local_scale=float(local_scale.get(i, 0.0)))

    def add_edges(edges: set[tuple[int, int]], edge_type: str) -> None:
        for u, v in sorted(edges):
            graph.add_edge(
                u,
                v,
                weight=_distance(coords, u, v),
                edge_type=edge_type,
                is_local=edge_type == "local",
                is_global=edge_type == "global",
            )

    add_edges(local_edges, "local")
    add_edges(global_edges - local_edges, "global")

    edge_lengths = {
        _edge_key(u, v): _distance(coords, u, v)
        for u, v in local_edges | global_edges | rejected_delaunay_edges
    }

    return {
        "graph": graph,
        "pos": pos,
        "id": labels,
        "index": index,
        "tri": simplices,
        "k": int(k),
        "effective_k": min(max(int(k), 0), max(n - 1, 0)),
        "local_scale": local_scale,
        "local_edges": local_edges,
        "global_edges": global_edges - local_edges,
        "delaunay_edges": delaunay_edges,
        "rejected_delaunay_edges": rejected_delaunay_edges,
        "edge_lengths": edge_lengths,
    }


def edge_records(graph_data: dict[str, Any]) -> list[dict[str, Any]]:
    graph: nx.Graph = graph_data["graph"]
    labels: dict[int, int] = graph_data["id"]
    records: list[dict[str, Any]] = []
    for u, v, attrs in graph.edges(data=True):
        records.append(
            {
                "source_index": int(u),
                "target_index": int(v),
                "source_id": int(labels[int(u)]),
                "target_id": int(labels[int(v)]),
                "edge_type": str(attrs.get("edge_type", "")),
                "length": float(attrs.get("weight", math.nan)),
            }
        )
    records.sort(key=lambda row: (row["edge_type"], row["source_index"], row["target_index"]))
    return records
