"""Partition HR training tasks without splitting shared directed road sections."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def windows(xy, metres=15):
    """Resample at one metre. Never join separate routes into a single window."""
    arc = np.r_[0., np.linalg.norm(np.diff(xy, axis=0), axis=-1).cumsum()]
    if arc[-1] < metres:
        return np.empty((0, metres + 1, 2))
    s = np.arange(0, np.floor(arc[-1]) + 1.)
    points = np.stack([np.interp(s, arc, u) for u in xy.T], axis=-1)
    return np.lib.stride_tricks.sliding_window_view(points, metres + 1, axis=0).swapaxes(1, 2)


def road_groups(tracks, metres=15, radius=2.5):
    """Connect two routes if all 16 aligned samples are within 2.5 m in XY."""
    keys = np.array(sorted(tracks))
    segments = [windows(tracks[k], metres) for k in keys]
    bank = np.concatenate(segments)
    route_ids = np.repeat(np.arange(len(keys)), [len(w) for w in segments])
    pairs = cKDTree(bank[:, 0]).query_pairs(radius, output_type="ndarray")
    pairs = pairs[route_ids[pairs[:, 0]] != route_ids[pairs[:, 1]]]
    edges = set()
    for start in range(0, len(pairs), 4096):
        a, b = pairs[start:start + 4096].T
        matches = (((bank[a] - bank[b]) ** 2).sum(-1) <= radius ** 2).all(1)
        edges.update(zip(route_ids[a[matches]], route_ids[b[matches]]))
    if not edges:
        return [[k] for k in keys]
    graph = coo_matrix((np.ones(len(edges)), np.asarray(sorted(edges)).T), shape=(len(keys),) * 2)
    _, labels = connected_components(graph, directed=False)
    groups = {}
    for label, key in zip(labels, keys):
        groups.setdefault(label, []).append(key)
    return list(groups.values())


def split_tasks(tasks, seed, tracks=None):
    """Query is training data. All instances of one route share a partition."""
    keys = sorted({int(t["route_id"]) for t in tasks})
    if len(keys) < 2:
        raise ValueError("Meta-training requires at least two different HR training routes")
    groups = ([[k] for k in keys] if tracks is None
              else road_groups({k: tracks[k] for k in keys}))
    if len(groups) < 2:
        raise ValueError("All training routes share road sections. Use a larger split or route_split=id.")
    target = max(1, len(keys) // 5)
    query = set()
    for group in np.random.RandomState(seed).permutation(len(groups)):
        if len(query) + len(groups[group]) <= target:
            query.update(groups[group])
    if not query:
        query.update(min(groups, key=len))
    return [[i for i, t in enumerate(tasks) if (int(t["route_id"]) in query) == flag]
            for flag in (False, True)]
