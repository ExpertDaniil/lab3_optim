"""Для каждого поставщика выбирается один тариф на всю партию."""
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import lil_matrix


def scenario(data, spec, count):
    demand = np.asarray(data["demand"], dtype=float) * spec["demand_factor"]
    suppliers = []
    for item in data["suppliers"][:count]:
        scale = spec["capacity_factors"].get(item["name"], 1.0)
        suppliers.append({**item, "capacity": item["capacity"] * scale})
    return suppliers, demand


def build(suppliers, demand, m_factor=1.0):
    """Блок переменных (поставщик, тариф): объёмы товаров и флаг тарифа."""
    n, p = len(suppliers), len(demand)
    shape = (n, 2, p + 1)
    index = np.arange(np.prod(shape)).reshape(shape)
    costs = np.zeros(shape)
    upper = np.full(shape, np.inf)
    upper[:, :, -1] = 1
    matrix = lil_matrix((p + 8*n, index.size))
    lower_rhs = np.full(matrix.shape[0], -np.inf)
    upper_rhs = np.zeros(matrix.shape[0])
    for j, amount in enumerate(demand):
        matrix[j, index[:, :, j].ravel()] = 1
        lower_rhs[j] = upper_rhs[j] = amount
    row = p
    for i, supplier in enumerate(suppliers):
        matrix[row, index[i, :, -1]] = 1
        upper_rhs[row] = 1
        row += 1
        matrix[row, index[i, :, :-1].ravel()] = 1
        upper_rhs[row] = supplier["capacity"]
        row += 1
        for k in range(2):
            quantities = index[i, k, :-1]
            switch = index[i, k, -1]
            capacity = supplier["capacity"]
            threshold = supplier["threshold"]
            limit = min(capacity, demand.sum(), threshold if k == 0 else np.inf)
            costs[i, k, :-1] = np.asarray(supplier["prices"]) * (1 - k * supplier["discount_pct"]/100)
            costs[i, k, -1] = supplier["fee"]
            # Физическая граница остаётся при любом выборе коэффициента M.
            matrix[row, quantities] = 1
            upper_rhs[row] = limit
            row += 1
            matrix[row, quantities] = 1
            matrix[row, switch] = -limit * m_factor
            row += 1
            matrix[row, quantities] = -1
            matrix[row, switch] = threshold if k else 1
            row += 1
    return costs, Bounds(0, upper.ravel()), LinearConstraint(matrix.tocsr(), lower_rhs, upper_rhs)


def solve(model, relaxed=False, log=False):
    costs, bounds, constraints = model
    options = {"disp": log, "presolve": True}
    start = perf_counter()
    if relaxed:
        # В модели есть только равенства и ограничения с верхней границей.
        eq = constraints.lb == constraints.ub
        res = linprog(costs.ravel(), A_eq=constraints.A[eq], b_eq=constraints.ub[eq],
                      A_ub=constraints.A[~eq], b_ub=constraints.ub[~eq],
                      bounds=np.column_stack([bounds.lb, bounds.ub]),
                      method="highs-ds", options=options)
    else:
        discrete = np.zeros_like(costs)
        discrete[:, :, -1] = 1
        res = milp(costs.ravel(), integrality=discrete.ravel(), bounds=bounds,
                   constraints=constraints, options={**options, "mip_rel_gap": 0.0})
    elapsed = (perf_counter() - start) * 1000
    if not res.success:
        raise RuntimeError(f"HiGHS, статус {res.status}: {res.message}")
    return res, res.x.reshape(costs.shape), elapsed


def greedy(suppliers, demand):
    """Самая дешёвая пара по исходному прайсу, затем расчёт тарифа по объёму."""
    remaining = demand.copy()
    free = np.array([s["capacity"] for s in suppliers], dtype=float)
    plan = np.zeros((len(suppliers), 2, len(demand)+1))
    pairs = [(price, i, j) for i, s in enumerate(suppliers) for j, price in enumerate(s["prices"])]
    for _, i, j in sorted(pairs):
        q = min(remaining[j], free[i])
        plan[i, 0, j] += q
        free[i] -= q
        remaining[j] -= q
    for i, s in enumerate(suppliers):
        volume = plan[i, 0].sum()
        if volume >= s["threshold"]:
            plan[i, 1, :-1] = plan[i, 0, :-1]
            plan[i, 0, :-1] = 0
            plan[i, 1, -1] = 1
        elif volume > 0:
            plan[i, 0, -1] = 1
    return plan
