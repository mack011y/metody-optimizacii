import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog

SEED = 10010
TOL = 1e-7

PRODUCTS = ["Хлеб белый", "Хлеб ржаной", "Батон", "Булочка сдобная",
            "Круассан", "Пирожок", "Багет", "Кекс"]
OVENS = ["Печь ротационная №1", "Печь ротационная №2", "Печь подовая"]


def generate_data(seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    n, m = len(PRODUCTS), len(OVENS)
    data = {
        "seed": seed,
        "products": PRODUCTS,
        "ovens": OVENS,
        "profit": rng.integers(15, 60, size=n).tolist(),
        "oven_time": np.round(rng.uniform(0.005, 0.05, size=(m, n)), 4).tolist(),
        "oven_cap": [14.0, 14.0, 10.0],
        "flour": np.round(rng.uniform(0.2, 0.6, size=n), 3).tolist(),
        "flour_max": 130.0,
        "labor": np.round(rng.uniform(0.01, 0.04, size=n), 3).tolist(),
        "labor_max": 22.0,
        "demand": rng.integers(150, 500, size=n).tolist(),
    }
    return data


def build_and_solve(data: dict, oven_cap_scale: float = 1.0,
                    flour_scale: float = 1.0, labor_scale: float = 1.0,
                    demand_scale: float = 1.0):
    n = len(data["products"])
    c = -np.array(data["profit"], dtype=float)

    A_ub, b_ub, rows = [], [], []
    oven_time = np.array(data["oven_time"], dtype=float)
    for i in range(len(data["ovens"])):
        A_ub.append(oven_time[i])
        b_ub.append(data["oven_cap"][i] * oven_cap_scale)
        rows.append(f"Печь: {data['ovens'][i]}")
    A_ub.append(np.array(data["flour"], dtype=float))
    b_ub.append(data["flour_max"] * flour_scale)
    rows.append("Мука, кг")
    A_ub.append(np.array(data["labor"], dtype=float))
    b_ub.append(data["labor_max"] * labor_scale)
    rows.append("Труд, чел*ч")

    bounds = [(0, d * demand_scale) for d in data["demand"]]

    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                  bounds=bounds, method="highs")
    return res, np.array(A_ub), np.array(b_ub), rows, bounds


def verify(data: dict, x: np.ndarray, A_ub: np.ndarray, b_ub: np.ndarray,
           bounds) -> dict:
    x = np.asarray(x, dtype=float)
    viol_A = np.maximum(A_ub @ x - b_ub, 0.0).max()
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    viol_b = max((lo - x).max(), (x - hi).max(), 0.0)
    obj = float(np.dot(data["profit"], x))
    return {
        "max_violation_constraints": float(viol_A),
        "max_violation_bounds": float(viol_b),
        "feasible": bool(viol_A <= TOL and viol_b <= TOL),
        "objective_recomputed": obj,
    }


def shadow_prices(res, rows, bounds, x):
    out = []
    marg = res.ineqlin.marginals
    for k, r in enumerate(rows):
        out.append({"Ограничение": r, "Теневая цена, руб/ед": round(-marg[k], 4),
                    "Активно": bool(abs(res.slack[k]) <= 1e-6)})
    for j, p in enumerate(bounds):
        if x[j] >= p[1] - 1e-6:
            out.append({"Ограничение": f"Спрос: {PRODUCTS[j]}",
                        "Теневая цена, руб/ед": round(-res.upper.marginals[j], 4),
                        "Активно": True})
    return pd.DataFrame(out)


def main():
    data = generate_data()
    with open("data/variant_data.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    log = []

    res, A_ub, b_ub, rows, bounds = build_and_solve(data)
    log.append(f"[base] статус: {res.status} ({res.message})")
    assert res.status == 0, "Базовый сценарий не решён!"
    x_base = res.x
    obj_base = -res.fun
    chk = verify(data, x_base, A_ub, b_ub, bounds)
    log.append(f"[base] цель (солвер): {obj_base:.2f} руб; пересчёт NumPy: "
               f"{chk['objective_recomputed']:.2f} руб; допустимо: {chk['feasible']}"
               f" (max нарушение {chk['max_violation_constraints']:.2e})")

    plan = pd.DataFrame({
        "Изделие": data["products"],
        "Выпуск, ед/сутки": np.round(x_base, 1),
        "Спрос, ед/сутки": data["demand"],
        "Прибыль, руб": np.round(np.array(data["profit"]) * x_base, 1),
    })
    plan.to_csv("results/solution_base.csv", index=False)

    sp = shadow_prices(res, rows, bounds, x_base)
    sp.to_csv("results/shadow_prices.csv", index=False)
    log.append("[base] теневые цены активных ограничений:\n" +
               sp[sp["Активно"]].to_string(index=False))

    scenarios = {
        "Базовый": {},
        "Дефицитный (-20% муки)": {"flour_scale": 0.8},
        "Стрессовый (-20% муки и -20% печей)": {"flour_scale": 0.8, "oven_cap_scale": 0.8},
    }
    scen_rows = []
    scen_objs = {}
    for name, kw in scenarios.items():
        r, A2, b2, _, bnd2 = build_and_solve(data, **kw)
        if r.status == 0:
            chk2 = verify(data, r.x, A2, b2, bnd2)
            obj = -r.fun
            scen_objs[name] = obj
            log.append(f"[{name}] статус: optimal; цель {obj:.2f} руб; "
                       f"проверка допустимости: {chk2['feasible']}")
            scen_rows.append({"Сценарий": name, "Статус": "optimal",
                              "Прибыль, руб": round(obj, 2),
                              "Изм. к базе, %": round(100 * (obj - obj_base) / obj_base, 2)})
            if name != "Базовый":
                plan_out = pd.DataFrame({"Изделие": data["products"],
                                         "Выпуск": np.round(r.x, 1)})
                plan_out.to_csv(f"results/solution_{name.split(' ')[0].lower()}.csv", index=False)
        else:
            log.append(f"[{name}] статус: {r.status} ({r.message})")
            scen_rows.append({"Сценарий": name, "Статус": r.message,
                              "Прибыль, руб": None, "Изм. к базе, %": None})
    pd.DataFrame(scen_rows).to_csv("results/scenarios.csv", index=False)

    flour_idx = rows.index("Мука, кг")
    lam_flour = -res.ineqlin.marginals[flour_idx]
    delta_b = -0.2 * data["flour_max"]
    pred = lam_flour * delta_b
    actual = scen_objs["Дефицитный (-20% муки)"] - obj_base
    log.append(f"[теневые цены] мука: λ = {lam_flour:.3f} руб/кг; прогноз Δцели = "
               f"{pred:.1f} руб; факт = {actual:.1f} руб (линейный прогноз локален)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(data["products"], x_base, label="План")
    ax.bar(data["products"], data["demand"], alpha=0.3, label="Спрос")
    ax.set_ylabel("ед/сутки"); ax.set_title("Оптимальный план выпуска (базовый сценарий)")
    ax.legend(); plt.xticks(rotation=30, ha="right"); plt.tight_layout()
    fig.savefig("results/plan_base.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    names = list(scen_objs.keys()); vals = [scen_objs[k] for k in names]
    ax.bar(names, vals, color=["#4C9F70", "#E0A458", "#C0504D"])
    ax.set_ylabel("прибыль, руб/сутки"); ax.set_title("Сценарный анализ")
    for i, v in enumerate(vals):
        ax.text(i, v * 0.98, f"{v:,.0f}".replace(",", " "), ha="center", va="top")
    plt.xticks(rotation=12, ha="right"); plt.tight_layout()
    fig.savefig("results/scenarios.png", dpi=130); plt.close(fig)

    with open("results/solver_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print("\n".join(log))


if __name__ == "__main__":
    main()
