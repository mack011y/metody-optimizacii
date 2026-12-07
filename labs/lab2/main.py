import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog

SEED = 10010
TOL = 1e-7

WAREHOUSES = ["Склад А", "Склад Б", "Склад В", "Склад Г"]
SHOPS = ["Магазин 1", "Магазин 2", "Магазин 3", "Магазин 4", "Магазин 5"]
MODES = ["авто", "ж/д"]


def generate_data(seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    nw, ns = len(WAREHOUSES), len(SHOPS)
    dist = np.round(rng.uniform(50, 600, size=(nw, ns)), 0)
    cost_auto = np.round(dist * rng.uniform(0.9, 1.1, size=(nw, ns)) * 1.0, 1)
    cost_rail = np.round(dist * rng.uniform(0.45, 0.6, size=(nw, ns)) + 250, 1)
    cap_auto = np.round(rng.uniform(40, 90, size=(nw, ns)), 0)
    cap_rail = np.round(rng.uniform(60, 140, size=(nw, ns)), 0)
    demand = rng.integers(60, 140, size=ns).tolist()
    total_d = sum(demand)
    supply = np.round(np.linspace(total_d * 1.5, total_d * 0.9, nw) / nw * 2, 0)
    supply = (supply * total_d * 1.35 / supply.sum()).round(0)
    return {
        "seed": seed,
        "warehouses": WAREHOUSES, "shops": SHOPS, "modes": MODES,
        "supply": supply.tolist(), "demand": demand,
        "dist_km": dist.tolist(),
        "cost": {"авто": cost_auto.tolist(), "ж/д": cost_rail.tolist()},
        "cap": {"авто": cap_auto.tolist(), "ж/д": cap_rail.tolist()},
    }


def arcs(data):
    return [(i, j, k) for k in data["modes"]
            for i in range(len(data["warehouses"]))
            for j in range(len(data["shops"]))]


def build_and_solve(data: dict, demand_scale: float = 1.0,
                    closed_arc=None):
    A = arcs(data)
    nw, ns = len(data["warehouses"]), len(data["shops"])
    c = np.array([data["cost"][k][i][j] for (i, j, k) in A])
    u = np.array([0.0 if (i, j, k) == closed_arc else data["cap"][k][i][j]
                  for (i, j, k) in A])

    A_ub, b_ub = [], []
    for i in range(nw):
        row = [1.0 if a[0] == i else 0.0 for a in A]
        A_ub.append(row); b_ub.append(data["supply"][i])
    A_eq, b_eq = [], []
    for j in range(ns):
        row = [1.0 if a[1] == j else 0.0 for a in A]
        A_eq.append(row); b_eq.append(round(data["demand"][j] * demand_scale, 2))

    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                  A_eq=np.array(A_eq), b_eq=np.array(b_eq),
                  bounds=[(0, uu) for uu in u], method="highs")
    return res, A, u


def verify(data, x, A, u, demand_scale=1.0):
    x = np.asarray(x)
    nw, ns = len(data["warehouses"]), len(data["shops"])
    out_sup = np.array([x[[a[0] == i for a in A]].sum() for i in range(nw)])
    in_dem = np.array([x[[a[1] == j for a in A]].sum() for j in range(ns)])
    viol_sup = float(np.maximum(out_sup - np.array(data["supply"]), 0).max())
    viol_dem = float(np.abs(in_dem - np.array(data["demand"]) * demand_scale).max())
    viol_cap = float(max((x - u).max(), (-x).max(), 0.0))
    obj = float(sum(data["cost"][k][i][j] * xx for (i, j, k), xx in zip(A, x)))
    return {"viol_supply": viol_sup, "viol_demand": viol_dem, "viol_capacity": viol_cap,
            "feasible": bool(max(viol_sup, viol_dem, viol_cap) <= TOL),
            "objective_recomputed": obj}


def greedy(data: dict):
    A = sorted(arcs(data), key=lambda a: data["cost"][a[2]][a[0]][a[1]])
    sup = list(map(float, data["supply"])); dem = list(map(float, data["demand"]))
    x = {a: 0.0 for a in A}
    for (i, j, k) in A:
        f = min(sup[i], dem[j], data["cap"][k][i][j])
        x[(i, j, k)] = f; sup[i] -= f; dem[j] -= f
    cost = sum(data["cost"][k][i][j] * f for (i, j, k), f in x.items())
    served = sum(dem)
    return cost, served


def to_mermaid(data, x, A, fname, title):
    lines = [f"---\ntitle: {title}\n---", "flowchart LR"]
    for i, w in enumerate(data["warehouses"]):
        lines.append(f'    W{i}["{w}<br/>запас {data["supply"][i]:.0f} т"]:::warehouse')
    for j, s in enumerate(data["shops"]):
        lines.append(f'    S{j}["{s}<br/>спрос {data["demand"][j]} т"]:::shop')
    e = 0
    auto_idx, rail_idx = [], []
    for (i, j, k), v in zip(A, x):
        if v <= 1e-6:
            continue
        lines.append(f'    W{i} -- "{k}: {v:.0f} т" --> S{j}')
        (auto_idx if k == "авто" else rail_idx).append(e)
        e += 1
    lines.append('    classDef warehouse fill:#4C9F70,stroke:#2f5d43,color:#fff,stroke-width:2px')
    lines.append('    classDef shop fill:#E0A458,stroke:#8a5a1e,color:#fff,stroke-width:2px')
    if auto_idx:
        lines.append('    linkStyle ' + ','.join(map(str, auto_idx)) + ' stroke:#2b6cb0,stroke-width:2px')
    if rail_idx:
        lines.append('    linkStyle ' + ','.join(map(str, rail_idx)) + ' stroke:#C0504D,stroke-width:2.5px')
    with open(fname, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def flow_table(data, x, A):
    rows = [{"Склад": data["warehouses"][i], "Магазин": data["shops"][j],
             "Вид": k, "Поток, т": round(float(v), 1),
             "Тариф, руб/т": data["cost"][k][i][j],
             "Загрузка дуги, %": round(100 * float(v) / data["cap"][k][i][j], 1)}
            for (i, j, k), v in zip(A, x) if v > 1e-6]
    return pd.DataFrame(rows)


def draw_network(data, x, A, fname, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.lines import Line2D

    nw, ns = len(data["warehouses"]), len(data["shops"])
    pos_w = {i: (0.0, -i) for i in range(nw)}
    pos_s = {j: (1.0, -j * (nw - 1) / (ns - 1)) for j in range(ns)}

    fig, ax = plt.subplots(figsize=(12.5, 7))
    fig.patch.set_facecolor("#fafbfd"); ax.set_facecolor("#fafbfd")
    maxflow = max(float(np.max(x)), 1e-9)

    for (i, j, k), v in zip(A, x):
        if v <= 1e-6:
            continue
        v = float(v)
        p0, p1 = pos_w[i], pos_s[j]
        rad = 0.10 if k == "авто" else -0.12
        color = "#2b6cb0" if k == "авто" else "#C0504D"
        arrow = FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}",
                                arrowstyle="-|>", mutation_scale=15,
                                shrinkA=34, shrinkB=34,
                                lw=1.2 + 5.0 * v / maxflow,
                                color=color, alpha=0.85, zorder=2)
        ax.add_patch(arrow)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        t = 0.32 if k == "авто" else 0.66
        mx, my = p0[0] + dx * t, p0[1] + dy * t
        L = (dx * dx + dy * dy) ** 0.5
        nx_, ny_ = -dy / L, dx / L
        off = rad * L * 0.9
        ax.text(mx + nx_ * off, my + ny_ * off, f"{k}: {v:.0f} т",
                fontsize=8.5, ha="center", va="center", color=color,
                fontweight="bold", zorder=4,
                bbox=dict(boxstyle="round,pad=0.28", fc="white",
                          ec=color, lw=0.9, alpha=0.95))

    for i, w in enumerate(data["warehouses"]):
        ax.scatter([0.0], [-i], s=2600, c="#4C9F70", zorder=3,
                   edgecolors="#2f5d43", linewidths=1.6)
        ax.text(0.0, -i, w.replace("Склад ", "Склад\n"), ha="center",
                va="center", fontsize=9, fontweight="bold", zorder=4)
        ax.text(-0.07, -i, f"запас {data['supply'][i]:.0f} т", ha="right",
                va="center", fontsize=9, color="#2f5d43")
    for j, s in enumerate(data["shops"]):
        yy = -j * (nw - 1) / (ns - 1)
        ax.scatter([1.0], [yy], s=2600, c="#E0A458", zorder=3,
                   edgecolors="#8a5a1e", linewidths=1.6)
        ax.text(1.0, yy, s.replace("Магазин ", "М"), ha="center",
                va="center", fontsize=9, fontweight="bold", zorder=4)
        ax.text(1.07, yy, f"спрос {data['demand'][j]} т", ha="left",
                va="center", fontsize=9, color="#8a5a1e")

    ax.legend(handles=[Line2D([], [], color="#2b6cb0", lw=3, label="авто"),
                       Line2D([], [], color="#C0504D", lw=3, label="ж/д"),
                       Line2D([], [], color="gray", lw=6, alpha=0.5,
                              label="толщина = объём потока")],
              loc="lower left", fontsize=9.5, framealpha=0.95)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    ax.set_xlim(-0.38, 1.38); ax.set_ylim(-nw + 0.3, 0.7)
    ax.axis("off")
    fig.savefig(fname, dpi=140, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    data = generate_data()
    with open("data/variant_data.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    log = []

    res, A, u = build_and_solve(data)
    log.append(f"[base] статус: {res.status} ({res.message})")
    assert res.status == 0
    x = res.x; obj = res.fun
    chk = verify(data, x, A, u)
    log.append(f"[base] стоимость (солвер): {obj:.1f} руб; пересчёт NumPy: "
               f"{chk['objective_recomputed']:.1f}; допустимо: {chk['feasible']} "
               f"(баланс вершин {chk['viol_demand']:.2e}, границы дуг {chk['viol_capacity']:.2e})")
    flow_table(data, x, A).to_csv("results/flows_base.csv", index=False)
    draw_network(data, x, A, "results/network_base.png",
                 "Оптимальные потоки (базовый сценарий)")
    to_mermaid(data, x, A, "results/network_base.mmd",
               "Оптимальные потоки (базовый сценарий)")

    sat = [{"Дуга": f"{data['warehouses'][i]}→{data['shops'][j]} ({k})",
            "Поток, т": round(float(v), 1), "Ёмкость, т": data["cap"][k][i][j],
            "Теневая цена ёмкости, руб/т": round(-res.upper.marginals[t], 2)}
           for t, ((i, j, k), v) in enumerate(zip(A, x))
           if v >= u[t] - 1e-6]
    sat_df = pd.DataFrame(sat)
    sat_df.to_csv("results/bottlenecks.csv", index=False)
    log.append("[base] насыщенные дуги (узкие места):\n" + sat_df.to_string(index=False))

    g_cost, g_unserved = greedy(data)
    gap = 100 * (g_cost - obj) / obj
    log.append(f"[жадная] стоимость {g_cost:.1f} руб, недопоставка {g_unserved:.1f} т, "
               f"зазор к оптимуму +{gap:.1f}%")

    t_load = int(np.argmax(x / np.maximum(u, 1e-9)))
    i0, j0, k0 = A[t_load]
    log.append(f"[отказ] закрываем самую загруженную дугу: "
               f"{data['warehouses'][i0]}→{data['shops'][j0]} ({k0}), "
               f"поток был {x[t_load]:.1f} т")
    res2, A2, u2 = build_and_solve(data, closed_arc=A[t_load])
    scen = [{"Сценарий": "Базовый", "Статус": "optimal",
             "Стоимость, руб": round(obj, 1), "Изм. к базе, %": 0.0}]
    if res2.status == 0:
        chk2 = verify(data, res2.x, A2, u2)
        dmg = res2.fun - obj
        log.append(f"[отказ] перерешено: стоимость {res2.fun:.1f} руб, "
                   f"ущерб +{dmg:.1f} руб (+{100*dmg/obj:.1f}%), допустимо: {chk2['feasible']}")
        scen.append({"Сценарий": "Отказ дуги", "Статус": "optimal",
                     "Стоимость, руб": round(res2.fun, 1),
                     "Изм. к базе, %": round(100 * dmg / obj, 2)})
        flow_table(data, res2.x, A2).to_csv("results/flows_arc_failure.csv", index=False)
        draw_network(data, res2.x, A2, "results/network_arc_failure.png",
                     f"Отказ дуги {data['warehouses'][i0]}→{data['shops'][j0]} ({k0})")
        to_mermaid(data, res2.x, A2, "results/network_arc_failure.mmd",
                   f"Отказ дуги {data['warehouses'][i0]}→{data['shops'][j0]} ({k0})")
    else:
        log.append(f"[отказ] статус: {res2.status} — спрос не может быть закрыт")
        scen.append({"Сценарий": "Отказ дуги", "Статус": "infeasible",
                     "Стоимость, руб": None, "Изм. к базе, %": None})

    res3, A3, u3 = build_and_solve(data, demand_scale=1.2)
    if res3.status == 0:
        chk3 = verify(data, res3.x, A3, u3, demand_scale=1.2)
        log.append(f"[спрос+20%] optimal, стоимость {res3.fun:.1f} руб "
                   f"(+{100*(res3.fun-obj)/obj:.1f}%), допустимо: {chk3['feasible']}")
        scen.append({"Сценарий": "Спрос +20%", "Статус": "optimal",
                     "Стоимость, руб": round(res3.fun, 1),
                     "Изм. к базе, %": round(100 * (res3.fun - obj) / obj, 2)})
        flow_table(data, res3.x, A3).to_csv("results/flows_demand_up.csv", index=False)
    else:
        need = sum(data["demand"]) * 1.2
        have = sum(data["supply"])
        log.append(f"[спрос+20%] статус: {res3.status} ({res3.message}). "
                   f"Конфликт: суммарный спрос {need:.0f} т против запаса {have:.0f} т "
                   f"и/или ёмкости дуг — ограничения спроса несовместны с запасами")
        scen.append({"Сценарий": "Спрос +20%", "Статус": "infeasible",
                     "Стоимость, руб": None, "Изм. к базе, %": None})
    pd.DataFrame(scen).to_csv("results/scenarios.csv", index=False)

    with open("results/solver_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print("\n".join(log))


if __name__ == "__main__":
    main()
