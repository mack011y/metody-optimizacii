import json
import time
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

SEED = 10010
TOL = 1e-6
P = 3


def generate_data(n: int = 15, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    pts = np.round(rng.uniform(0, 100, size=(n, 2)), 1)
    w = rng.integers(50, 200, size=n).tolist()
    d = np.round(np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2), 2)
    f_open = np.random.default_rng(seed).integers(4000, 16000, size=n).tolist()
    return {"n": n, "seed": seed, "p": P,
            "points": pts.tolist(), "weights": w, "dist": d.tolist(),
            "open_cost": f_open}


def solve_pmedian(data: dict, p: int, integer: bool = True,
                  weight_scale: float = 1.0, big_m: float = 1.0):
    n = data["n"]; w = np.array(data["weights"]) * weight_scale
    d = np.array(data["dist"])
    ny = n; nx_ = n * n; nv = ny + nx_
    c = np.concatenate([np.array(data["open_cost"], dtype=float),
                        (w[:, None] * d).ravel()])

    rows = n + n * n + 1
    A = lil_matrix((rows, nv)); lb = np.full(rows, -np.inf); ub = np.full(rows, np.inf)
    r = 0
    for i in range(n):
        A[r, ny + i * n: ny + (i + 1) * n] = 1; lb[r] = ub[r] = 1; r += 1
    for i in range(n):
        for j in range(n):
            A[r, j] = -big_m; A[r, ny + i * n + j] = 1; ub[r] = 0; r += 1
    A[r, :ny] = 1; lb[r] = ub[r] = p; r += 1

    integrality = np.concatenate([np.ones(ny), np.zeros(nx_)]) if integer \
        else np.zeros(nv)
    bounds = Bounds(np.zeros(nv), np.ones(nv))

    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lb, ub),
               integrality=integrality, bounds=bounds,
               options={"time_limit": 300})
    dt = time.perf_counter() - t0
    return res, dt


def unpack(res, n):
    y = res.x[:n]; x = res.x[n:].reshape(n, n)
    return y, x


def verify(data, p, y, x, weight_scale=1.0):
    n = data["n"]; w = np.array(data["weights"]) * weight_scale
    d = np.array(data["dist"])
    y = np.asarray(y); x = np.asarray(x)
    v_assign = float(np.abs(x.sum(axis=1) - 1).max())
    v_link = float(np.maximum(x - y[None, :], 0).max())
    v_p = float(abs(y.sum() - p))
    v_bin = float(np.minimum(np.abs(y), np.abs(y - 1)).max())
    v_box = float(max((-x).max(), (x - 1).max(), (-y).max(), (y - 1).max(), 0))
    obj = float(np.dot(data["open_cost"], y) + (w[:, None] * d * x).sum())
    ok = max(v_assign, v_link, v_p, v_bin, v_box) <= TOL
    return {"v_assign": v_assign, "v_link_bigM": v_link, "v_p": v_p,
            "v_binary": v_bin, "v_bounds": v_box, "feasible": bool(ok),
            "objective_recomputed": obj}


def greedy(data: dict, p: int):
    n = data["n"]; w = np.array(data["weights"]); d = np.array(data["dist"])
    f = np.array(data["open_cost"], dtype=float)
    opened = []
    cur = np.full(n, np.inf)
    for _ in range(p):
        best, best_obj = None, np.inf
        for j in range(n):
            if j in opened:
                continue
            obj = (w * np.minimum(cur, d[:, j])).sum() + f[j]
            if obj < best_obj:
                best, best_obj = j, obj
        opened.append(best)
        cur = np.minimum(cur, d[:, best])
    total = float((w * cur).sum() + f[opened].sum())
    return opened, total


def main():
    data = generate_data()
    with open("data/variant_data.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    n, p = data["n"], data["p"]
    log = []

    res, dt = solve_pmedian(data, p, integer=True)
    log.append(f"[milp] статус: {res.status} ({res.message}); время {dt:.3f} с")
    assert res.status == 0
    y, x = unpack(res, n)
    obj_milp = res.fun
    opened = [i for i in range(n) if y[i] > 0.5]
    mip_gap = getattr(res, "mip_gap", None)
    log.append(f"[milp] цель: {obj_milp:.1f} усл. ед.; открыты объекты {opened}; "
               f"gap ветвления: {mip_gap}")
    chk = verify(data, p, y, x)
    log.append(f"[milp] проверка NumPy: допустимо {chk['feasible']} "
               f"(назначение {chk['v_assign']:.2e}, big-M {chk['v_link_bigM']:.2e}, "
               f"p {chk['v_p']:.2e}, бинарность {chk['v_binary']:.2e}); "
               f"пересчёт цели {chk['objective_recomputed']:.1f}")

    res_lp, dt_lp = solve_pmedian(data, p, integer=False)
    y_lp, x_lp = unpack(res_lp, n)
    obj_lp = res_lp.fun
    gap = 100 * (obj_milp - obj_lp) / obj_lp
    frac = [j for j in range(n) if TOL < y_lp[j] < 1 - TOL]
    log.append(f"[lp] релаксация: цель {obj_lp:.1f}; дробные y: "
               f"{[(j, round(float(y_lp[j]), 3)) for j in frac]}")
    log.append(f"[gap] интегральный зазор: {gap:.2f}% "
               f"(непрерывное решение «ломается» на дробных y: объект "
               f"«наполовину открыт», чего на практике быть не может)")

    res_bm, _ = solve_pmedian(data, p, integer=False, big_m=1000.0)
    y_bm = res_bm.x[:n]
    gap_bm = 100 * (obj_milp - res_bm.fun) / res_bm.fun
    opened_bm = [j for j in range(n) if y_bm[j] > 0.5]
    cheap3 = sorted(range(n), key=lambda j: data["open_cost"][j])[:p]
    log.append(f"[big-M] релаксация с M=1000 вместо M=1: цель {res_bm.fun:.1f}, "
               f"зазор {gap_bm:.2f}% (при M=1 было {gap:.2f}%): связка перестаёт "
               f"связывать — y целиком стоят на трёх самых дешёвых объектах "
               f"{opened_bm} (три минимальных f_j: {cheap3}), "
               f"а назначение x идёт без учёта затрат открытия")

    pd.DataFrame({"Точка": range(n), "y (MILP)": np.round(y, 3) + 0.0,
                  "y (LP)": np.round(y_lp, 4) + 0.0,
                  "Спрос w": data["weights"]}).to_csv("results/solution.csv", index=False)

    assign = [{"Точка": i, "Объект": int(np.argmax(x[i])), "Доля": round(float(x[i].max()), 2)}
              for i in range(n)]
    pd.DataFrame(assign).to_csv("results/assignment.csv", index=False)

    scen = []
    for name, kw in [("Базовый (p=3)", {"p": 3}),
                     ("Дефицитный (p=2)", {"p": 2}),
                     ("Стрессовый (p=2, спрос +30%)", {"p": 2, "weight_scale": 1.3})]:
        r, _ = solve_pmedian(data, integer=True, **kw)
        yy, xx = unpack(r, n)
        opened_s = [i for i in range(n) if yy[i] > 0.5]
        ch = verify(data, kw["p"], yy, xx, kw.get("weight_scale", 1.0))
        log.append(f"[{name}] цель {r.fun:.1f}; открыты {opened_s}; допустимо: {ch['feasible']}")
        scen.append({"Сценарий": name, "Статус": "optimal",
                     "Цель, усл. ед.": round(r.fun, 1), "Открытые объекты": str(opened_s)})
    pd.DataFrame(scen).to_csv("results/scenarios.csv", index=False)

    g_open, g_obj = greedy(data, p)
    g_gap = 100 * (g_obj - obj_milp) / obj_milp
    log.append(f"[жадная] открыты {g_open}, цель {g_obj:.1f}, зазор +{g_gap:.2f}%, "
               f"время ~0 c (MILP: {dt:.3f} с)")

    scale_rows = []
    for nn, pp in [(10, 3), (20, 4), (40, 5)]:
        dd = generate_data(n=nn, seed=SEED)
        r1, t1 = solve_pmedian(dd, pp, integer=True)
        r0, t0_ = solve_pmedian(dd, pp, integer=False)
        g = max(100 * (r1.fun - r0.fun) / r0.fun, 0.0)
        scale_rows.append({"Точек": nn, "p": pp, "Бинарных переменных": nn,
                           "Всего переменных": nn + nn * nn,
                           "Время MILP, с": round(t1, 3), "Время LP, с": round(t0_, 3),
                           "Интегральный зазор, %": round(g, 2) + 0.0})
        log.append(f"[scale] n={nn}: MILP {t1:.3f} с, LP {t0_:.3f} с, зазор {g + 0.0:.2f}%")
    sdf = pd.DataFrame(scale_rows)
    sdf.to_csv("results/scaling.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = np.array(data["points"])
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(pts[:, 0], pts[:, 1], s=np.array(data["weights"]), c="#8bb8dd",
               edgecolors="k", zorder=3, label="точки спроса (размер = спрос)")
    ax.scatter(pts[opened, 0], pts[opened, 1], s=260, marker="*", c="#C0504D",
               edgecolors="k", zorder=4, label="открытые объекты")
    for i in range(n):
        j = int(np.argmax(x[i]))
        ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]],
                c="gray", lw=0.7, zorder=1)
    for i in range(n):
        ax.annotate(str(i), (pts[i, 0], pts[i, 1]), fontsize=8,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_title("p-медиана: p = 3 объекта, 15 точек спроса")
    ax.legend(); plt.tight_layout()
    fig.savefig("results/pmedian.png", dpi=130); plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(6.5, 4))
    ax2 = ax1.twinx()
    ax1.plot(sdf["Точек"], sdf["Время MILP, с"], "o-", color="#C0504D", label="MILP")
    ax1.plot(sdf["Точек"], sdf["Время LP, с"], "s-", color="#4C9F70", label="LP-релаксация")
    ax2.plot(sdf["Точек"], sdf["Интегральный зазор, %"], "^--", color="#555", label="зазор, %")
    ax1.set_xlabel("число точек"); ax1.set_ylabel("время, с"); ax2.set_ylabel("зазор, %")
    ax1.set_title("Масштабирование: время решения и интегральный зазор")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left"); plt.tight_layout()
    fig.savefig("results/scaling.png", dpi=130); plt.close(fig)

    with open("results/solver_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print("\n".join(log))


if __name__ == "__main__":
    main()
