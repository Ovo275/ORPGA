"""Partition edits with exact gains at fixed affine maps."""

VERSION = "partition_edits_v1"


def canonical(groups, sizes):
    seen = set()
    out = []
    for group in groups:
        nodes = tuple(sorted((int(v), int(i)) for v, i in group))
        if not nodes:
            continue
        if len({v for v, i in nodes}) != len(nodes):
            raise ValueError("Duplicate view in one group")
        for node in nodes:
            v, i = node
            if v < 0 or v >= len(sizes) or i < 0 or i >= sizes[v] or node in seen:
                raise ValueError("Illegal or duplicated observation")
            seen.add(node)
        out.append(nodes)
    out.extend(((v, i),) for v, n in enumerate(sizes) for i in range(n) if (v, i) not in seen)
    return tuple(sorted(out))


def flat_canonical(groups):
    return tuple(sorted(tuple(sorted(g)) for g in groups if len(g)))


def proposals(left, right, a, b, views):
    """Generate feasible edits involving two groups."""
    old = flat_canonical((left, right))
    out = {}
    if not set(views[list(left)]) & set(views[list(right)]):
        out[flat_canonical((left + right,))] = "merge"
    for target, source, moving in ((left, right, b), (right, left, a)):
        occupied = [n for n in target if views[n] == views[moving]]
        displaced = occupied[0] if occupied else None
        new_target = tuple(n for n in target if n != displaced) + (moving,)
        remainder = tuple(n for n in source if n != moving)
        if displaced is None:
            out[flat_canonical((new_target, remainder))] = "move"
        else:
            out[flat_canonical((new_target, remainder, (displaced,)))] = "replace_release"
            out[flat_canonical((new_target, remainder + (displaced,)))] = "swap"
    if len(left) > 1 and len(right) > 1:
        out[
            flat_canonical(
                ((a, b), tuple(n for n in left if n != a), tuple(n for n in right if n != b))
            )
        ] = "pair_split"
    out.pop(old, None)
    return out
