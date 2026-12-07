import numpy as np
from scipy.optimize import linprog

TOL = 1e-9

c = np.array([5.0, 4.0])
A = np.array([[6.0, 4.0],
              [1.0, 2.0],
              [-1.0, 1.0]])
b = np.array([24.0, 6.0, 1.0])


def simplex(c, A, b, verbose=True):
    m, n = A.shape

    def vname(k):
        return f"x{k + 1}" if k < n else f"s{k - n + 1}"
    N = n + m
    Aext = np.hstack([A, np.eye(m)])
    cext = np.concatenate([c, np.zeros(m)])

    basis = list(range(n, N))
    nonbasis = list(range(n))

    history = []
    it = 0
    while True:
        B = Aext[:, basis]
        B_inv = np.linalg.inv(B)
        x_B = B_inv @ b
        c_B = cext[basis]
        reduced = {j: cext[j] - c_B @ (B_inv @ Aext[:, j]) for j in nonbasis}

        x_full = np.zeros(N)
        x_full[basis] = x_B
        z = float(c_B @ x_B)
        history.append({"it": it, "basis": list(basis),
                        "vertex": x_full[:n].copy(), "z": z,
                        "reduced": dict(reduced)})

        if verbose:
            red_str = ", ".join(f"c̄_{vname(j)}={reduced[j]:.2f}" for j in nonbasis)
            print(f"Ит. {it}: базис {[vname(k) for k in basis]}, "
                  f"вершина {np.round(x_full[:n], 3)}, z = {z:.2f}")
            print(f"        редуц. стоимости: {red_str}")

        entering = [j for j in nonbasis if reduced[j] > TOL]
        if not entering:
            if verbose:
                print("        все c̄ ≤ 0 → оптимум")
            return x_full[:n], z, history

        j_in = min(entering)
        d = B_inv @ Aext[:, j_in]
        ratios = [(x_B[i] / d[i], i) for i in range(m) if d[i] > TOL]
        if not ratios:
            raise RuntimeError("Задача неограниченна (unbounded)")
        min_ratio = min(r for r, _ in ratios)
        i_out = min(i for r, i in ratios if abs(r - min_ratio) <= TOL)

        if verbose:
            print(f"        входит {vname(j_in)}, ratio test → выбывает "
                  f"{vname(basis[i_out])}")
        basis[i_out] = j_in
        nonbasis = [k for k in range(N) if k not in basis]
        it += 1


def main():
    print("=== Собственный симплекс-метод ===")
    x, z, hist = simplex(c, A, b)

    print("\n=== Итог собственной реализации ===")
    print("x* =", np.round(x, 6), " z* =", round(z, 6))
    path = [tuple(float(v) for v in np.round(h["vertex"], 3)) for h in hist]
    print("Путь по вершинам:", " → ".join(map(str, path)))

    print("\n=== Сверка с HiGHS ===")
    res = linprog(-c, A_ub=A, b_ub=b, bounds=(0, None), method="highs")
    x_h, z_h = res.x, -res.fun
    print("HiGHS: x* =", np.round(x_h, 6), " z* =", round(z_h, 6))

    ok_x = np.allclose(x, x_h, atol=1e-6)
    ok_z = abs(z - z_h) <= 1e-6
    print(f"Решения совпадают (atol=1e-6): {ok_x}; цели совпадают: {ok_z}")

    viol = max((A @ x - b).max(), (-x).max(), 0.0)
    print(f"Допустимость (NumPy, max нарушение): {viol:.2e}")
    assert ok_x and ok_z and viol <= 1e-7, "Сверка не пройдена"
    print("СВЕРКА ПРОЙДЕНА: собственный симплекс ≡ HiGHS")


if __name__ == "__main__":
    main()
