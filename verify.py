"""Проверка по данным договоров без матриц и объекта решателя."""
import numpy as np

TOL = 1e-7


def verify(suppliers, demand, plan, claimed=None, relaxed=False, factor=1):
    if not np.isfinite(plan).all():
        raise ValueError("Неконечные значения в плане")
    checks = []

    def test(label, violation):
        error = float(max(violation, 0))
        checks.append((label, error, error <= TOL))

    total = 0.0
    for j, need in enumerate(demand):
        test(f"Спрос {j+1}", abs(plan[:, :, j].sum() - need))
    for supplier, offer in zip(suppliers, plan, strict=True):
        name = supplier["name"]
        capacity = supplier["capacity"]
        threshold = supplier["threshold"]
        test(f"{name} один тариф", offer[:, -1].sum() - 1)
        test(f"{name} мощность", offer[:, :-1].sum() - capacity)
        for k, row in enumerate(offer):
            prefix = f"{name} тариф {k}"
            amounts, flag = row[:-1], row[-1]
            volume = amounts.sum()
            lower = threshold if k else 1
            ceiling = min(capacity, float(sum(demand)))
            if k == 0:
                ceiling = min(ceiling, threshold)
            test(prefix + " объёмы ≥ 0", -min(amounts))
            test(prefix + " флаг от 0 до 1", max(-flag, flag - 1))
            if not relaxed:
                test(prefix + " целочисленность", abs(flag - round(flag)))
                test(prefix + " отключённый тариф", volume if flag < 0.5 else 0)
            test(prefix + " порог", lower * flag - volume)
            test(prefix + " предел", volume - ceiling)
            test(prefix + " big-M", volume - ceiling * factor * flag)
            subtotal = np.dot(amounts, supplier["prices"])
            if k:
                subtotal -= subtotal * supplier["discount_pct"] / 100
            total += subtotal + flag * supplier["fee"]
    if claimed is not None:
        test("Пересчёт стоимости", abs(total - claimed))
    failed = [label for label, _, ok in checks if not ok]
    if failed:
        raise ValueError(f"Нарушены условия: {failed}")
    return total, checks
