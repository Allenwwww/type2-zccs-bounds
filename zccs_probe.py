"""General Type-II (K, M, Z, N)-ZCCS numerical phase search and structural probe.

Uses Levenberg-Marquardt with analytic Jacobian to test whether unimodular
Type-II ZCCS exist for given (K, M, Z, N), especially when c = ceil(N/L) does
not divide M or M < c.
"""
import argparse
import math
import time
import numpy as np


def lm_solve(fun_and_jac, x0, max_iter=350, ftol=1e-14, gtol=1e-13):
    """Pure-NumPy Levenberg-Marquardt solver (handles under- and over-determined systems)."""
    x = x0.astype(np.float64).copy()
    r, J = fun_and_jac(x, True)
    cost = 0.5 * float(np.dot(r, r))
    if cost < 1e-28:
        return x, cost
    n = x.size
    A = J.T @ J
    g = J.T @ r
    lam = 1e-3 * max(float(np.max(np.diag(A))), 1.0)
    eye = np.eye(n)
    nu = 2.0

    for _ in range(max_iter):
        if cost < 1e-28 or float(np.max(np.abs(g))) < gtol:
            break
        accepted = False
        for _try in range(12):
            # Solve (A + lam * I) dx = -g
            try:
                dx = np.linalg.solve(A + lam * eye, -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            if float(np.linalg.norm(dx)) < 1e-14 * (float(np.linalg.norm(x)) + 1e-14):
                return x, cost
            x_new = x + dx
            r_new = fun_and_jac(x_new, False)
            cost_new = 0.5 * float(np.dot(r_new, r_new))
            pred = 0.5 * float(np.dot(dx, lam * dx - g))
            if cost_new < cost and pred > 0.0:
                rho = (cost - cost_new) / pred
                x = x_new
                cost_prev = cost
                cost = cost_new
                r, J = fun_and_jac(x, True)
                A = J.T @ J
                g = J.T @ r
                lam *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                nu = 2.0
                accepted = True
                if (cost_prev - cost) < ftol * max(cost_prev, 1e-30) and cost < 1e-24:
                    return x, cost
                break
            else:
                lam *= nu
                nu *= 2.0
        if not accepted:
            break
    return x, cost


def all_correlations_np(x):
    """x: shape (K, M, N) complex. Returns dict tau -> (K, K) matrix."""
    K, M, N = x.shape
    res = {}
    for tau in range(-(N - 1), N):
        if tau >= 0:
            a = x[:, :, :N - tau].reshape(K, -1)
            b = x[:, :, tau:].reshape(K, -1)
        else:
            a = x[:, :, -tau:].reshape(K, -1)
            b = x[:, :, :N + tau].reshape(K, -1)
        res[tau] = a @ b.conj().T
    return res


def probe_case(K, M, Z, N, starts=20, max_nfev=800, seed=20261126, tol=1e-9):
    L = N - Z + 1
    assert 1 <= Z <= N
    tail_taus = list(range(L, N))
    pairs = np.triu_indices(K, 1)
    nvars = K * M * N

    # Build sparse-like indexing for analytic Jacobian cleanly and fast.
    # For each variable (k, m, n), x[k,m,n] = exp(i * theta[k,m,n]), dx/dtheta = i*x.
    # Instead of (nvars, K, M, N) dense tensor which is large for big K*M*N,
    # compute Jacobian directly per (k, m, n) slice using vectorized block ops!
    def residual_and_jac(theta, want_jac=False):
        x = np.exp(1j * theta.reshape(K, M, N))
        # Equations:
        # 1) tau = 0, upper triangle i < j (K*(K-1)/2 complex eqs)
        # 2) tau in tail_taus, all (i, j) (K*K complex eqs per tau)
        # Weight all by sqrt(2) so sum of squares equals full sum over all ordered pairs & +/- tau
        vals = []
        a0 = x.reshape(K, -1)
        g0 = a0 @ a0.conj().T
        vals.append(g0[pairs])
        for tau in tail_taus:
            a = x[:, :, :N - tau].reshape(K, -1)
            b = x[:, :, tau:].reshape(K, -1)
            vals.append((a @ b.conj().T).ravel())
        w = np.concatenate(vals)
        r = np.sqrt(2.0) * np.concatenate([w.real, w.imag])
        if not want_jac:
            return r

        # Analytic Jacobian: shape (2 * n_complex, K * M * N)
        n_c = w.size
        J_c = np.zeros((n_c, K, M, N), dtype=np.complex128)
        ix = 1j * x
        ix_conj = -1j * x.conj()

        # tau = 0: g0[p, q] = sum_{m,n} x[p,m,n] * conj(x[q,m,n])
        # d g0[p,q] / d theta[p,m,n] = i * x[p,m,n] * conj(x[q,m,n])
        # d g0[p,q] / d theta[q,m,n] = -i * x[p,m,n] * conj(x[q,m,n])
        n0 = pairs[0].size
        if n0 > 0:
            p_idx, q_idx = pairs
            row_idx = np.arange(n0)
            term = ix[p_idx] * x[q_idx].conj()
            J_c[row_idx, p_idx, :, :] += term
            J_c[row_idx, q_idx, :, :] -= term
        offset = n0

        for tau in tail_taus:
            # g[p, q] = sum_{m, n=0..N-tau-1} x[p,m,n] * conj(x[q,m,n+tau])
            # Flatten index idx = p*K + q
            # For fixed p, q:
            #   d/d theta[p, m, n] = i * x[p,m,n] * conj(x[q,m,n+tau])  for n < N-tau
            #   d/d theta[q, m, n+tau] = -i * x[p,m,n] * conj(x[q,m,n+tau]) for n < N-tau
            L_len = N - tau
            p_grid, q_grid = np.divmod(np.arange(K * K), K)
            rows = offset + np.arange(K * K)
            prod = ix[p_grid, :, :L_len] * x[q_grid, :, tau:].conj()
            J_c[rows, p_grid, :, :L_len] += prod
            J_c[rows, q_grid, :, tau:] -= prod
            offset += K * K

        J_c = J_c.reshape(n_c, nvars)
        J = np.sqrt(2.0) * np.vstack([J_c.real, J_c.imag])
        return r, J

    rng = np.random.default_rng(seed)
    # Finite-difference Jacobian check
    z_test = rng.uniform(-math.pi, math.pi, nvars)
    d_test = rng.normal(size=nvars)
    d_test /= np.linalg.norm(d_test)
    r_plus = residual_and_jac(z_test + 1e-6 * d_test, False)
    r_minus = residual_and_jac(z_test - 1e-6 * d_test, False)
    _, J_test = residual_and_jac(z_test, True)
    jac_err = np.max(np.abs((r_plus - r_minus) / 2e-6 - J_test @ d_test))
    assert jac_err < 1e-6, f"Jacobian check failed: {jac_err}"

    best_max = float("inf")
    best_cost = float("inf")
    best_x = None
    hits = 0
    max_list = []

    for s_idx in range(starts):
        init = rng.uniform(-math.pi, math.pi, nvars)
        sol_x, sol_cost = lm_solve(residual_and_jac, init, max_iter=max_nfev)
        x = np.exp(1j * sol_x.reshape(K, M, N))
        # Direct independent max error check
        errs = []
        a0 = x.reshape(K, -1)
        g0 = a0 @ a0.conj().T - (M * N) * np.eye(K)
        errs.append(np.max(np.abs(g0)))
        for tau in tail_taus:
            a = x[:, :, :N - tau].reshape(K, -1)
            b = x[:, :, tau:].reshape(K, -1)
            errs.append(np.max(np.abs(a @ b.conj().T)))
        mx = float(max(errs))
        max_list.append(mx)
        if mx < tol:
            hits += 1
        if mx < best_max:
            best_max = mx
            best_cost = float(2.0 * sol_cost)
            best_x = x
        # Early exit only if we already got several crisp hits
        if hits >= 3 and s_idx >= 5:
            break

    return {
        "K": K, "M": M, "Z": Z, "N": N,
        "L": L, "c": math.ceil(N / L),
        "rajen": M * L,
        "unimod_bound": (M * N) // math.ceil(N / L),
        "thm1": N * (M // math.ceil(N / L)),
        "starts_run": len(max_list),
        "hits": hits,
        "best_max": best_max,
        "best_sqsum": best_cost,
        "median_max": float(np.median(max_list)),
        "best_x": best_x,
    }


def analyze_solution(x, M, Z, N):
    """Print structural diagnostics (column-space ranks, block ranks) for a found solution."""
    K = x.shape[0]
    L = N - Z + 1
    c = math.ceil(N / L)
    col_ranks = []
    col_svals = []
    for n in range(N):
        U = x[:, :, n].T  # (M, K)
        sv = np.linalg.svd(U, compute_uv=False)
        col_ranks.append(int(np.sum(sv > 1e-6)))
        col_svals.append(np.round(sv, 3).tolist())
    # Check pairwise column orthogonality ||U_i^* U_j||_max
    orth_pairs = []
    for i in range(N):
        for j in range(i + 1, N):
            val = np.max(np.abs(x[:, :, i] @ x[:, :, j].conj().T))
            if val < 1e-6:
                orth_pairs.append((i, j))
    # Block matrices A_q of shape (M*L, K)
    block_ranks = []
    for q in range(c):
        cols = list(range(q * L, min((q + 1) * L, N)))
        Aq = x[:, :, cols].reshape(K, -1).T
        sv = np.linalg.svd(Aq, compute_uv=False)
        block_ranks.append(int(np.sum(sv > 1e-6)))
    print(f"    -> col ranks: {col_ranks}, block ranks: {block_ranks}, orth col pairs: {orth_pairs}")
    print(f"    -> col singular values: {col_svals}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("basic", "deep"), default="basic")
    parser.add_argument("--starts", type=int, default=20)
    parser.add_argument("--max-nfev", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()

    if args.suite == "basic":
        suite = [
            (2, 3, 5, [5, 6]),
            (3, 2, 2, [2, 3]),
            (2, 3, 3, [1, 2]),
            (3, 3, 3, [3, 4]),
            (4, 3, 3, [3, 4]),
            (3, 3, 4, [4, 5, 6]),
            (3, 3, 5, [5, 6, 7]),
            (3, 4, 5, [4, 5]),
            (2, 4, 5, [1, 2, 3]),
            (4, 4, 5, [5, 6]),
        ]
    else:
        suite = [
            (3, 3, 5, [5, 6]),       # c=2, M=3: ColBd=5 (exact!), verify K=5 reachable
            (2, 4, 5, [3]),          # L=2, c=3, M=2: UniBd=3, check if K=3 impossible
            (2, 5, 6, [4]),          # L=2, c=3, M=2: UniBd=4 (reachable via CCC x H2)
            (4, 4, 5, [6, 7]),       # L=2, c=3, M=4: UniBd=6
            (5, 3, 3, [4, 5]),       # L=1, c=3, M=5: UniBd=5, ColBd=6
            (5, 4, 5, [7, 8]),       # L=2, c=3, M=5: UniBd=8, Thm1=5
            (3, 4, 4, [2, 3]),       # L=1, c=4, M=3: UniBd=3, ColBd=4
            (2, 4, 4, [2, 3]),       # L=1, c=4, M=2: UniBd=2
            (2, 6, 7, [2, 3]),       # L=2, c=4, M=2: UniBd=3
            (3, 5, 7, [4, 5]),       # L=3, c=3, M=3: c|M, UniBd=7, Thm1=7? wait Z=5,N=7 -> L=3,c=3
            (2, 5, 7, [3, 4]),       # L=3, c=3, M=2: UniBd=4, Thm1=0
        ]

    t0 = time.time()
    print(f"{'(M,Z,N)':<10} {'L':>2} {'c':>2} {'Rajen':>5} {'UniBd':>5} {'ColBd':>5} {'Thm1':>4} | {'K':>2} {'hits':>7} {'best_max':>11} {'med_max':>11}")
    print("-" * 88)
    for M, Z, N, ks in suite:
        col_bd = N * (M // 2) if Z >= 2 else M * N
        for idx, K in enumerate(ks):
            res = probe_case(K, M, Z, N, starts=args.starts, max_nfev=args.max_nfev,
                             seed=args.seed + 1000 * M + 100 * Z + 10 * N + K)
            tag = f"({M},{Z},{N})" if idx == 0 else ""
            print(f"{tag:<10} {res['L']:>2} {res['c']:>2} {res['rajen']:>5} {res['unimod_bound']:>5} {col_bd:>5} {res['thm1']:>4} | "
                  f"{K:>2} {res['hits']:>3}/{res['starts_run']:<3} {res['best_max']:>11.3e} {res['median_max']:>11.3e}",
                  flush=True)
            if res["hits"] > 0 and K > res["thm1"]:
                analyze_solution(res["best_x"], M, Z, N)
    print(f"\nElapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
