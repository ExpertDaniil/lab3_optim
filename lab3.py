"""ЛР № 3. Запуск всех экспериментов: python lab3.py."""
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generate_data import DATA
from model import build, greedy, scenario, solve
from verify import verify

OUT = Path(__file__).resolve().parent / "results"
REPEATS = 7


def table(filename, columns, rows):
    with (OUT / filename).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def gap(lp, integer):
    return 100 * (integer - lp) / integer


def timed_solver(model, relaxed):
    times = []
    for _ in range(REPEATS):
        result, plan, elapsed = solve(model, relaxed)
        times.append(elapsed)
    return result, plan, median(times)


def compare_scenarios(data):
    plans, checks, cases = [], [], []
    for case in data["scenarios"]:
        name = case["name"]
        suppliers, demand = scenario(data, case, data["base_count"])
        model = build(suppliers, demand)
        print(f"\n=== {name}: LP, затем MILP ===", flush=True)
        solve(model, relaxed=True, log=True)
        solve(model, log=True)
        lp, fractional, lp_time = timed_solver(model, True)
        mip, integer, mip_time = timed_solver(model, False)
        greedy_times = []
        for _ in range(REPEATS):
            start = perf_counter()
            heuristic = greedy(suppliers, demand)
            greedy_times.append((perf_counter() - start) * 1000)
        for method, plan, objective in [("LP", fractional, lp.fun), ("MILP", integer, mip.fun),
                                        ("Жадный", heuristic, None)]:
            actual, details = verify(suppliers, demand, plan, objective, relaxed=method == "LP")
            checks.extend((name, method, *item) for item in details)
            if method == "Жадный":
                greedy_cost = actual
            for supplier, offer in zip(suppliers, plan, strict=True):
                for tariff, row in zip(["обычный", "оптовый"], offer, strict=True):
                    plans.append((name, method, supplier["name"], tariff, row[-1], *row[:-1], sum(row[:-1])))
        cases.append((name, lp.fun, mip.fun, gap(lp.fun, mip.fun), mip.mip_gap * 100,
                      mip.mip_dual_bound, mip.mip_node_count, greedy_cost,
                      100 * (greedy_cost / mip.fun - 1), lp_time, mip_time, median(greedy_times)))
    table("solution.csv", ["Сценарий", "Метод", "Поставщик", "Тариф", "Флаг", *data["goods"], "Всего"], plans)
    table("verification.csv", ["Сценарий", "Метод", "Ограничение", "Нарушение", "Пройдено"], checks)
    table("scenarios.csv", ["Сценарий", "LP", "MILP", "Разрыв LP %", "MIP gap %", "Нижняя оценка MILP",
                            "Узлы", "Жадный", "Переплата %", "LP мс", "MILP мс", "Жадный мс"], cases)


def compare_bounds(data):
    suppliers, demand = scenario(data, data["scenarios"][0], data["base_count"])
    rows = []
    for factor in [1, 1000]:
        model = build(suppliers, demand, factor)
        print(f"\n=== Множитель M: {factor} ===", flush=True)
        lp, x, _ = solve(model, relaxed=True, log=True)
        mip, y, _ = solve(model, log=True)
        verify(suppliers, demand, x, lp.fun, relaxed=True, factor=factor)
        verify(suppliers, demand, y, mip.fun, factor=factor)
        rows.append((factor, lp.fun, mip.fun, gap(lp.fun, mip.fun), mip.mip_node_count, mip.mip_gap*100))
    table("big_m.csv", ["Множитель M", "LP", "MILP", "Разрыв LP %", "Узлы", "MIP gap %"], rows)


def scaling(data):
    rows = []
    for n in data["sizes"]:
        suppliers, demand = scenario(data, data["scenarios"][0], n)
        model = build(suppliers, demand)
        lp, x, lp_time = timed_solver(model, True)
        mip, y, mip_time = timed_solver(model, False)
        verify(suppliers, demand, x, lp.fun, relaxed=True)
        verify(suppliers, demand, y, mip.fun)
        rows.append((n, 2*n, lp_time, mip_time, gap(lp.fun, mip.fun), mip.mip_gap*100,
                     lp.fun, mip.fun, mip.mip_node_count))
    table("scaling.csv", ["Поставщики", "Бинарные", "LP мс", "MILP мс", "Разрыв LP %",
                          "MIP gap %", "LP", "MILP", "Узлы"], rows)
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "lab3", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    sizes = [r[0] for r in rows]
    for ax, title in zip(axes, ["Медианное время, мс", "Разрыв, %"]):
        ax.set_title(title, loc="left")
        ax.set_xlabel("Число поставщиков")
        ax.set_xticks(sizes)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    for ax, labels, index in [(axes[0], ["LP", "MILP"], 2), (axes[1], ["LP и MILP", "Итоговый MIP gap"], 4)]:
        for j, label in enumerate(labels):
            ax.plot(sizes, [r[index+j] for r in rows], marker="o", label=label,
                    color=["#006d77", "#b94f1c"][j])
        ax.legend(frameon=False)
    fig.savefig(OUT / "scaling.svg", metadata={"Date": None})
    plt.close(fig)


def run():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    compare_scenarios(data)
    compare_bounds(data)
    scaling(data)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        run()
    elif sys.argv[1:]:
        sys.exit("Запуск: python lab3.py")
    else:
        OUT.mkdir(exist_ok=True)
        with (OUT / "highs.log").open("w", encoding="utf-8") as log:
            process = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--worker"],
                                     stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            sys.exit("Ошибка расчёта. См. results/highs.log")
        print((OUT / "scenarios.csv").read_text(encoding="utf-8-sig").strip())
