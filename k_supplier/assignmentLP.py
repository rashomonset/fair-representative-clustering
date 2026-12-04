from gurobipy import GRB
import gurobipy as gp
import numpy as np

import time

from helper_routines import compute_k_supplier_cost
from utils import *


def randomized_rounding(X,l,prng):
    m, n = X.shape
    allocations = []
    for _ in range(l):
        allocation = []
        for j in range(n):
            p = np.maximum(X[:, j], 0)
            p /= p.sum()
            allocation.append(prng.choice(m, p=p))
        allocations.append(allocation)
    return np.asarray(allocations)


def max_min_allocation(utilities, eligible, seed, logfile, timelimit=None):
    """
    m agents
    n goods
    utilities[i,j] = utility of good j for agent i 
    """
    m, n = utilities.shape
    model = gp.Model("maxmin")
    model.setParam("Threads", 1)
    model.setParam("Seed", seed)
    model.setParam("LogToConsole", 0)
    model.setParam("Logfile",logfile)
    if timelimit is not None:
        model.setParam("TimeLimit",timelimit)

    x = model.addVars(m, n, lb=0, name="x", vtype=GRB.CONTINUOUS)
    T = model.addVar(lb=0, name="T", vtype=GRB.CONTINUOUS)
    model.addConstrs(
        (gp.quicksum(x[i, j] for i in range(m)) == 1 for j in range(n))
    )
    model.addConstrs(
        (
            gp.quicksum(utilities[i, j] * x[i, j] for j in range(n)) >= T
            for i in range(m)
        )
    )
    model.addConstrs(
        x[i, j] == 0
        for i in range(m)
        for j in range(n)
        if not eligible[i, j]
    )
    model.setObjective(T, GRB.MAXIMIZE)
    model.optimize()
    assignments = np.array([[x[i, j].X for j in range(n)] for i in range(m)])
    return T.X, assignments


def assignment_LP(I, objective, prepared, l_values=None, timelimit=None):

    prng = np.random.default_rng(I["seed"])
    (U, centers, assignments, counts, candidate_idx,
    eligible, radius, replacement_radius, prep_runtime) = prepared

    start = time.perf_counter()
    LP_obj, x = max_min_allocation(
        utilities=U,
        eligible=eligible,
        seed=I["seed"],
        logfile=f"logs/{I['dataset']}_assignment_LP_{I['seed']}.log",
        timelimit=timelimit,
    )
    x = np.where(eligible, np.maximum(x, 0), 0)
    lp_runtime = time.perf_counter() - start

    l_values = (
        {2**i for i in range(11)}
        if l_values is None else set(l_values)
    )

    rounding_runtime = 0
    evaluation_runtime = 0
    best_metric = -np.inf
    best_allocation = None
    outputs = []

    columns = np.arange(U.shape[1])
    client_idx = np.asarray(I["C_idx"])

    for trial in range(1, max(l_values) + 1):

        # Generate a rounded allocation
        start = time.perf_counter()
        allocation = randomized_rounding(x, 1, prng)[0]
        rounding_runtime += time.perf_counter() - start

        # Evaluate before center reassignment
        start = time.perf_counter()
        metrics = compute_metrics(counts, allocation)
        metric = metrics[f"{objective}_metric_min"]

        if metric > best_metric:
            best_metric = metric
            best_allocation = allocation.copy()
            best_metrics = metrics

        evaluation_runtime += time.perf_counter() - start

        if trial in l_values:
            center_idx = candidate_idx[best_allocation, columns]
            outputs.append({
                "runtime": (
                    prep_runtime
                    + lp_runtime
                    + rounding_runtime
                    + evaluation_runtime
                ),
                "l":trial,
                "apx_ratio":3,
                "pre_cost":radius,
                "post_cost": compute_clustering_cost(
                    I, assignments, best_allocation, candidate_idx
                ),
                "replacement_radius": replacement_radius,
                "cost_bound": radius + replacement_radius,
                "LP_obj":LP_obj,
                **compute_metrics(
                    counts, best_allocation
                ),
            })
    return outputs
