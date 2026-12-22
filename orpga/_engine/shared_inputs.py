def complete_partition(groups, sizes):
    groups = [tuple(sorted(tuple(map(int, x)) for x in g)) for g in groups if len(g)]
    nodes = [x for g in groups for x in g]
    if len(nodes) != len(set(nodes)):
        raise ValueError("Observation assigned more than once")
    if any(len(set(v for v, i in g)) != len(g) for g in groups):
        raise ValueError("A group repeats a view")
    domain = {(v, i) for v, n in enumerate(sizes) for i in range(n)}
    if not set(nodes) <= domain:
        raise ValueError("Assignment outside input indices")
    return tuple(sorted(groups + [(x,) for x in sorted(domain - set(nodes))]))
