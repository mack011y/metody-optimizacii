import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).parent.parent))
from main import generate_data, build_and_solve  # noqa: E402

data = generate_data()
NAMES = data["products"]
n = len(NAMES)
MIN_SHARE = 0.1
m_min = np.round(np.array(data["demand"]) * MIN_SHARE, 1)


def check_feasible(flour_scale=1.0, oven_scale=1.0, with_min=True):
    oven_time = np.array(data["oven_time"])
    A_ub = [row * 1.0 for row in oven_time]
    b_ub = [data["oven_cap"][i] * oven_scale for i in range(3)]
    A_ub.append(np.array(data["flour"]))
    b_ub.append(data["flour_max"] * flour_scale)
    A_ub.append(np.array(data["labor"]))
    b_ub.append(data["labor_max"])
    bounds = [(m_min[j] if with_min else 0.0, data["demand"][j]) for j in range(n)]
    res = linprog(np.zeros(n), A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                  bounds=bounds, method="highs")
    return res


def elastic_filter(flour_scale=1.0, oven_scale=1.0):
    oven_time = np.array(data["oven_time"])
    n_res = 3 + 1 + 1
    nv = n + n_res + n
    c = np.zeros(nv)
    c[n:] = 1.0

    A_rows, b_rows = [], []
    res_matrix = list(oven_time) + [np.array(data["flour"]), np.array(data["labor"])]
    res_rhs = [data["oven_cap"][i] * oven_scale for i in range(3)]
    res_rhs += [data["flour_max"] * flour_scale, data["labor_max"]]
    res_names = list(data["ovens"]) + ["Мука", "Труд"]
    for k in range(n_res):
        row = np.zeros(nv)
        row[:n] = res_matrix[k]
        row[n + k] = -1.0
        A_rows.append(row); b_rows.append(res_rhs[k])
    for j in range(n):
        row = np.zeros(nv)
        row[j] = -1.0
        row[n + n_res + j] = -1.0
        A_rows.append(row); b_rows.append(-m_min[j])

    bounds = [(0, data["demand"][j]) for j in range(n)] + [(0, None)] * (n_res + n)
    res = linprog(c, A_ub=np.array(A_rows), b_ub=np.array(b_rows),
                  bounds=bounds, method="highs")
    return res, n_res, res_names, res_rhs


def main():
    log = []

    r0 = check_feasible(with_min=True)
    log.append(f"[база + обязательства] статус: {r0.status} "
               f"({'допустима' if r0.status == 0 else 'НЕДОПУСТИМА'})")

    r1 = check_feasible(flour_scale=0.8, oven_scale=0.8, with_min=True)
    log.append(f"[стресс + обязательства] статус: {r1.status} ({r1.message.strip()})")

    res, n_res, res_names, res_rhs = elastic_filter(flour_scale=0.8, oven_scale=0.8)
    e_res = res.x[n:n + n_res]
    e_min = res.x[n + n_res:]
    log.append(f"[elastic filter] статус: {res.status}; суммарное смещение: {res.fun:.2f}")

    rows = []
    for k, name in enumerate(res_names):
        if e_res[k] > 1e-7:
            rows.append({"Ограничение": name, "Текущий лимит": round(res_rhs[k], 1),
                         "Необходимое смягчение": round(e_res[k], 2),
                         "Новый лимит": round(res_rhs[k] + e_res[k], 1)})
    for j in range(n):
        if e_min[j] > 1e-7:
            rows.append({"Ограничение": f"Обязательство: {NAMES[j]}",
                         "Текущий лимит": m_min[j],
                         "Необходимое смягчение": round(e_min[j], 2),
                         "Новый лимит": round(m_min[j] - e_min[j], 2)})
    df = pd.DataFrame(rows)
    df.to_csv("elastic_result.csv", index=False)
    log.append("[elastic filter] минимальная коррекция:\n" + df.to_string(index=False))

    oven_time = np.array(data["oven_time"])
    A_ub = list(oven_time) + [np.array(data["flour"]), np.array(data["labor"])]
    b_new = [res_rhs[k] + e_res[k] for k in range(n_res)]
    bounds = [(m_min[j] - e_min[j], data["demand"][j]) for j in range(n)]
    r2 = linprog(np.zeros(n), A_ub=np.array(A_ub), b_ub=np.array(b_new),
                 bounds=bounds, method="highs")
    log.append(f"[проверка] после коррекции статус: {r2.status} "
               f"({'допустима — фильтр сработал' if r2.status == 0 else 'ОШИБКА'})")

    x2 = r2.x
    viol_A = float(np.maximum(np.array(A_ub) @ x2 - np.array(b_new), 0).max())
    lo = np.array([bb[0] for bb in bounds]); hi = np.array([bb[1] for bb in bounds])
    viol_b = float(max((lo - x2).max(), (x2 - hi).max(), 0.0))
    log.append(f"[проверка] max нарушение после коррекции: {max(viol_A, viol_b):.2e}")

    out = "\n".join(log)
    Path("elastic_log.txt").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
