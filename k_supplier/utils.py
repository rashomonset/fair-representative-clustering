from k_supplier_3apx import k_supplier_3apx
from helper_routines import *
import numpy as np


def assign_points_l1(points, centers):
    assignments = np.zeros(len(points), dtype=int)
    min_distances = l1_distances(points, centers[0])
    for center_index in range(1, len(centers)):
        distances = l1_distances(
            points,
            centers[center_index],
        )
        closer = distances < min_distances
        min_distances[closer] = distances[closer]
        assignments[closer] = center_index
    return assignments


def client_representatives(I):
    prng = np.random.default_rng(I["seed"])
    client_idx = np.asarray(I["C_idx"])
    clients = I["U"][client_idx]
    selected = [prng.integers(len(clients))]
    min_distances = l1_distances(clients, clients[selected[0]])

    for _ in range(1, I["k"]):
        if min_distances.max() == 0:
            break
        next_idx = np.argmax(min_distances)
        selected.append(next_idx)
        np.minimum(
            min_distances,
            l1_distances(clients, clients[next_idx]),
            out=min_distances,
        )
    return client_idx[selected], float(min_distances.max())


def replacement_candidates(I, centers, radius):
    t, k = I["t"], len(centers)
    candidate_idx = np.full((t, k), -1, dtype=int)
    distances = np.full((t, k), np.inf)
    for i in range(t):
        facilities = np.asarray(I["GG_idx"][i], dtype=int)
        if facilities.size == 0:
            continue
        for j, center in enumerate(centers):
            d = l1_distances(I["U"][facilities], center)
            nearest = np.argmin(d)
            candidate_idx[i, j] = facilities[nearest]
            distances[i, j] = d[nearest]
    nearest_radius = distances.min(axis=0).max()
    replacement_radius = max(radius / 2, nearest_radius)
    eligible = distances <= replacement_radius
    return candidate_idx, eligible, float(replacement_radius)


def k_supplier(I,seed):
    S, S_idx, cost, apx_ratio = k_supplier_3apx(I,seed)
    _, positions = np.unique(S_idx, return_index=True)
    positions = np.sort(positions)
    S = np.asarray(S)[positions]
    S_idx = np.asarray(S_idx)[positions]
    return S, S_idx, cost, apx_ratio


def create_utility_matrix(I, objective):
    representative_idx, radius = client_representatives(I)
    centers = I["U"][representative_idx]
    assignments = assign_points_l1(I["U"], centers)
    candidate_idx, eligible, replacement_radius = replacement_candidates(
        I, centers, radius
    )
    counts = prepare_group_cluster_counts(I, assignments)[:, :len(centers)]
    denominators = counts.sum(axis=1 if objective=="global" else 0, keepdims=True)
    U = np.divide(
        counts,
        denominators,
        out=np.zeros_like(counts, dtype=float),
        where=denominators > 0,
    )
    U[~eligible] = 0
    return (
        U,
        centers,
        assignments,
        counts,
        candidate_idx,
        eligible,
        radius,
        replacement_radius,
    )


def compute_objective(allocations,utilities):
    m, n = utilities.shape
    T = np.zeros(m)
    for i in range(n):
        T[allocations[i]] += utilities[allocations[i],i]
    return min(T)


def compute_group_representation_metric(I, assignments, allocations, objective):
    G = np.asarray(I["G"], dtype=int)
    cluster_sizes = np.bincount(assignments, minlength=I["k"])
    group_sizes = np.bincount(G, minlength=I["t"])
    metric = np.zeros(I["t"])
    for j, group in enumerate(allocations):
        members = assignments == j
        hits = np.count_nonzero(G[members] == group)
        if objective=="global":
            metric[group] += hits / group_sizes[group]
        else:
            metric[group] += hits / cluster_sizes[j]
    return metric.min()


def prepare_group_cluster_counts(I,assignments):
    G = np.asarray(I["G"], dtype=int)
    t, k = I["t"], I["k"]
    return np.bincount(
        G * k + assignments,
        minlength=t * k,
    ).reshape(t, k)


def compute_metrics(counts, allocations):

    group_sizes = counts.sum(axis=1)
    cluster_sizes = counts.sum(axis=0)

    t = group_sizes.shape[0]
    global_metric = np.zeros(t)
    local_metric = np.zeros(t)

    for j, group in enumerate(allocations):
        hits = counts[group, j]
        global_metric[group] += hits / group_sizes[group]
        local_metric[group] += hits / cluster_sizes[j]

    return {
        "center_groups": allocations.tolist(),

        "global_metric_by_group": global_metric.tolist(),
        "global_metric_min": float(global_metric.min()),
        "global_metric_max": float(global_metric.max()),
        "global_metric_std": float(global_metric.std()),

        "local_metric_by_group": local_metric.tolist(),
        "local_metric_min": float(local_metric.min()),
        "local_metric_max": float(local_metric.max()),
        "local_metric_std": float(local_metric.std()),
    }

def compute_clustering_cost(I, assignments, allocations, candidate_idx):
    center_idx = candidate_idx[allocations, np.arange(len(allocations))]
    centers = I["U"][center_idx]
    clients = np.asarray(I["C_idx"])
    return np.abs(
        I["U"][clients] - centers[assignments[clients]]
    ).sum(axis=1).max()

def compute_metrics_baseline(I, center_idx):

    G = np.asarray(I["G"], dtype=int)
    t = I["t"]

    centers = I["U"][center_idx]
    assignments = assign_points_l1(
        I["U"],
        centers,
    )
    center_groups = G[center_idx]
    group_sizes = np.bincount(G, minlength=t)
    cluster_sizes = np.bincount(assignments, minlength=I["k"])

    local_metric = np.zeros(t, dtype=float)
    global_metric = np.zeros(t, dtype=float)

    for j, allocated_group in enumerate(center_groups):
        members = assignments == j
        cluster_size = int(members.sum())
        if cluster_size == 0:
            continue
        hits = np.bincount(G[members], minlength=t)
        global_metric[allocated_group] += hits[allocated_group] / group_sizes[allocated_group]
        local_metric[allocated_group] += hits[allocated_group] / cluster_sizes[j]

    return {
        "centers": I["U"][center_idx].tolist(),
        "center_groups": center_groups.tolist(),

        "global_metric_by_group": global_metric.tolist(),
        "global_metric_min": float(global_metric.min()),
        "global_metric_max": float(global_metric.max()),
        "global_metric_std": float(global_metric.std()),

        "local_metric_by_group": local_metric.tolist(),
        "local_metric_min": float(local_metric.min()),
        "local_metric_max": float(local_metric.max()),
        "local_metric_std": float(local_metric.std()),
    }
