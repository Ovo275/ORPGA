from __future__ import annotations

import math
import numpy as np


def get_adjacent_tri(tri, index):
    adj_list = []
    for item in tri.simplices:
        if index in item:
            adj_list.append(list(item))
    return adj_list


def order_tri(tri, adj, index):
    item_edge = []
    ordered_edge = []
    # 点顺序
    for edge in adj:
        while edge[0] != index:
            item = edge.pop(0)
            edge.append(item)
        item_edge.append(edge)
    first = item_edge.pop(0)
    # 边顺序
    ordered_edge.append(first)
    # 公共点
    while len(item_edge) != 0:
        item = item_edge.pop(0)
        flag = False
        for i in range(len(ordered_edge)):
            first = ordered_edge[i]
            # 待插入在first后面
            if item[1] == first[2]:
                ordered_edge.insert(i + 1, item)
                flag = True
                break
            # 待插入在first前面
            elif item[2] == first[1]:
                ordered_edge.insert(i, item)
                flag = True
                break
        if flag == False:
            item_edge.append(item)
    return ordered_edge


def calculate_sequence(graph):
    sequence = dict()
    for i in range(graph["graph"].number_of_nodes()):
        edge_sets_tmp = get_adjacent_tri(graph["tri"], i)
        edge_sets = order_tri(graph["tri"], edge_sets_tmp, i)
        sequence[i] = edge_sets
    return sequence


def calculate_cosine(a, b, c):
    # 使用余弦定理计算角C
    cos_C = (a**2 + b**2 - c**2) / (2 * a * b)
    C = math.acos(cos_C)
    return math.degrees(C)


def calculate_angles(A, B, C):
    # 计算三角形的边长
    c = math.sqrt((A[0] - B[0]) ** 2 + (A[1] - B[1]) ** 2)
    a = math.sqrt((B[0] - C[0]) ** 2 + (B[1] - C[1]) ** 2)
    b = math.sqrt((C[0] - A[0]) ** 2 + (C[1] - A[1]) ** 2)
    # 计算每个角的大小
    angle_A = calculate_cosine(b, c, a)
    angle_B = calculate_cosine(a, c, b)
    angle_C = calculate_cosine(a, b, c)

    # 将角度从小到大排序并返回
    angles = np.array([angle_A, angle_B, angle_C])
    # sorted_angles = np.sort(angles)
    return angles


def calculate_diff_angle(source_tris, source_pts, target_tris, target_pts):
    iter = max(len(source_tris), len(target_tris))
    turn = min(len(source_tris), len(target_tris))
    left_top_angles = []
    right_top_angles = []
    # 计算顶角度数
    for left_tri in source_tris:
        x, y, z = left_tri
        left_angle = calculate_angles(source_pts[x], source_pts[y], source_pts[z])
        left_top_angles.append(left_angle[0])
    for right_tri in target_tris:
        x, y, z = right_tri
        right_angle = calculate_angles(target_pts[x], target_pts[y], target_pts[z])
        right_top_angles.append(right_angle[0])

    left_top_angles = np.array(left_top_angles)
    right_top_angles = np.array(right_top_angles)
    sum_top_angel = np.sum(left_top_angles) + np.sum(right_top_angles)

    lam = 2.1
    W_s = 0

    for t in range(iter):
        w_x = 0
        tri_simi = 0
        for i in range(turn):
            left_tri = source_tris[(i + t) % turn]
            right_tri = target_tris[i]
            x, y, z = left_tri
            left_angle = calculate_angles(source_pts[x], source_pts[y], source_pts[z])
            x, y, z = right_tri
            right_angle = calculate_angles(target_pts[x], target_pts[y], target_pts[z])
            ij_diff_angle = np.sum(np.abs(left_angle - right_angle))
            w_x = 1 - math.log(1 + lam * ij_diff_angle / 180)
            tri_simi += (left_angle[0] + right_angle[0]) * w_x / sum_top_angel
        if W_s < tri_simi:
            W_s = tri_simi

    return W_s


def calculate_tri_simi(source_graph, target_graph):
    source_sequence = calculate_sequence(source_graph)
    target_sequence = calculate_sequence(target_graph)
    tri_topo_simi = np.zeros((len(source_sequence), len(target_sequence)))
    for i in range(len(source_sequence)):
        for j in range(len(target_sequence)):
            source_tris = source_sequence[i]
            target_tris = target_sequence[j]
            wdiff = calculate_diff_angle(
                source_tris, source_graph["pos"], target_tris, target_graph["pos"]
            )
            tri_topo_simi[i, j] = wdiff
    return tri_topo_simi


def threshold_candidates(similarity: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    if similarity.size == 0:
        return pairs
    for i in range(similarity.shape[0]):
        for j in range(similarity.shape[1]):
            if similarity[i, j] >= threshold:
                pairs.append((i, j))
    return pairs
