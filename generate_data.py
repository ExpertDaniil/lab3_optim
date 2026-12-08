"""Воспроизводимые предложения поставщиков для варианта 13."""
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "variant13.json"


def generate():
    rng = np.random.default_rng(10018)
    demand = rng.integers(50, 91, 4).tolist()
    suppliers = []
    for i in range(40):
        suppliers.append({
            "name": f"П{i+1}",
            "capacity": int(rng.integers(85, 131)),
            "threshold": int(rng.integers(60, 85)),
            "discount_pct": int(rng.integers(5, 16)),
            "fee": int(rng.integers(200, 601)),
            "prices": rng.integers(70, 141, 4).tolist(),
        })
    return {
        "seed": 10018,
        "variant": 13,
        "goods": ["Бумага", "Картон", "Плёнка", "Скотч"],
        "demand": demand,
        "suppliers": suppliers,
        "base_count": 5,
        "sizes": [5, 10, 20, 40],
        "scenarios": [
            {"name": "Базовый", "demand_factor": 1, "capacity_factors": {}},
            {"name": "Дефицитный", "demand_factor": 1, "capacity_factors": {"П1": 0.5}},
            {"name": "Стрессовый", "demand_factor": 1.2, "capacity_factors": {"П1": 0.5}},
        ],
    }


if __name__ == "__main__":
    DATA.write_text(json.dumps(generate(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
