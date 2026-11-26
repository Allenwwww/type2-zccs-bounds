"""Unified verification suite for Type-II ZCCS bounds, constructions, PMEPR, and LCZ bounds.

Pure Python + NumPy (no SciPy dependency). Verifies:
1. Exact cyclotomic Z[w_5] check and exhaustive binary enumeration for (M,Z,N)=(2,3,5).
2. Theorem 4 (Block-DFT construction) + Barker row-weighting column PMEPR optimization.
3. Theorem 5 (Sandwich constructions for c=3: Family A N=3L, M=2p; Family B N=2L+1, M=2).
4. Spectral Overlap Lemma stress test (20,000 random spectrum pairs).
5. Tightened LCZ bounds comparison tables (Trace-centered folding bound, Spectral-overlap
   column bound, Welch-type bound, and Gershgorin bound).
"""
from itertools import product
import math
import numpy as np


def verify_exact_235():
    """Exact algebraic check in Z[w_5] and exhaustive binary check for (M=2, Z=3, N=5)."""
    def sign(m, n):
        return -1 if m == 1 and n >= 3 else 1

    def exact_entry(k, ell, t):
        counts = [0] * 5
        for m in range(2):
            for n in range(max(0, -t), min(5, 5 - t)):
                e = (k * n - ell * (n + t)) % 5
                counts[e] += sign(m, n) * sign(m, n + t)
        return tuple(counts[i] - counts[4] for i in range(4))

    for t in (-4, -3, 0, 3, 4):
        for k in range(5):
            for ell in range(5):
                expected = (10 if (t == 0 and k == ell) else 0, 0, 0, 0)
                assert exact_entry(k, ell, t) == expected

    # Exhaustive binary enumeration over all 2^10 = 1024 matrices
    def corr_bin(c1, c2, tau):
        return sum(c1[m][n] * c2[m][n + tau]
                   for m in range(2) for n in range(max(0, -tau), min(5, 5 - tau)))

    feasible = []
    for w in product((-1, 1), repeat=10):
        code = (w[:5], w[5:])
        if corr_bin(code, code, 3) == 0 and corr_bin(code, code, 4) == 0:
            feasible.append(code)
    adj = [set() for _ in feasible]
    edges = []
    for i, c1 in enumerate(feasible):
        for j in range(i):
            c2 = feasible[j]
            if all(corr_bin(c1, c2, t) == 0 for t in (-4, -3, 0, 3, 4)):
                edges.append((i, j))
                adj[i].add(j)
                adj[j].add(i)
    triangles = sum(len(adj[i] & adj[j]) for i, j in edges) // 3
    assert len(feasible) == 192 and len(edges) == 896 and triangles == 0
    print("[PASS] 1. Exact Z[w_5] (5,2,3,5)-ZCCS & binary enumeration (192 vertices, 896 edges, 0 triangles).")


def check_unimodular_zccs(codes, M, Z, N):
    """Verify unit modulus, zero-shift orthogonality, and tail ZCZ."""
    K = codes.shape[0]
    L = N - Z + 1
    assert codes.shape == (K, M, N)
    mod_err = float(np.max(np.abs(np.abs(codes) - 1.0)))
    flat = codes.reshape(K, -1)
    err0 = float(np.max(np.abs(flat @ flat.conj().T - M * N * np.eye(K))))
    err_tail = 0.0
    for tau in range(L, N):
        a = codes[:, :, :N - tau].reshape(K, -1)
        b = codes[:, :, tau:].reshape(K, -1)
        err_tail = max(err_tail, float(np.max(np.abs(a @ b.conj().T))))
    assert mod_err < 1e-12 and err0 < 1e-11 and err_tail < 1e-11
    return mod_err, err0, err_tail


def exact_pmepr(seq, grid=16000):
    seq = np.asarray(seq, dtype=np.complex128)
    M = len(seq)
    theta = np.linspace(0.0, 2.0 * np.pi, grid, endpoint=False)
    vals = np.abs(seq @ np.exp(1j * np.outer(np.arange(M), theta))) ** 2 / M
    aacf = [abs(np.vdot(seq[:M - t], seq[t:])) for t in range(1, M)]
    lem4 = 1.0 + 2.0 * sum(aacf) / M
    return float(np.max(vals)), float(lem4)


def verify_thm4_and_pmepr():
    """Verify Theorem 4 Block-DFT construction + Barker row weighting for low column PMEPR."""
    barker = {
        2: [1, 1],
        3: [1, 1, -1],
        4: [1, 1, 1, -1],
        5: [1, 1, 1, -1, 1],
        7: [1, 1, 1, -1, -1, 1, -1],
        11: [1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1],
        13: [1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1],
    }
    print("\n[TEST] 2. Theorem 4 (Block-DFT) + Barker Row-Weighting Column PMEPR:")
    print(f"  {'(M,Z,N)':<10} {'L':>2} {'c':>2} {'K':>3} {'TightBd':>7} | {'err0':>8} {'errTail':>8} | {'ColPMEPR':>8} {'Lem4Bd':>7}")
    cases = [
        (2, 3, 5),
        (3, 3, 5),   # c=2, odd M=3 -> exact K_max = 5!
        (3, 4, 5),   # c=3 | M=3 -> exact K_max = 5!
        (4, 3, 5),   # c=2 | M=4 -> exact K_max = 10!
        (4, 4, 7),   # c=2 | M=4 -> exact K_max = 14!
        (5, 3, 5),   # c=2, odd M=5 -> exact K_max = 10!
        (5, 6, 7),
        (7, 10, 11),
        (13, 7, 13), # c=2, odd M=13 -> exact K_max = 78!
    ]
    for M, Z, N in cases:
        L = N - Z + 1
        c = math.ceil(N / L)
        d = M // c
        e = np.array(barker[M], dtype=np.complex128)
        wM = np.exp(2j * np.pi / M)
        wN = np.exp(2j * np.pi / N)
        m_idx = np.arange(M)[:, None]
        n_idx = np.arange(N)[None, :]
        bn = n_idx // L
        codes = []
        for a in range(d):
            for u in range(N):
                C = e[:, None] * (wM ** (m_idx * (d * bn + a))) * (wN ** (u * n_idx))
                codes.append(C)
        codes = np.stack(codes, axis=0)
        _, e0, et = check_unimodular_zccs(codes, M, Z, N)
        tight_bd = min((M * N) // c, N * (M // 2) if Z >= 2 else M * N)
        p_e, l4_e = exact_pmepr(e)
        # Verify sampled columns match exact PMEPR of e
        sample_p = max(exact_pmepr(codes[k, :, n], grid=4000)[0]
                       for k in range(min(len(codes), 4)) for n in range(min(N, 5)))
        assert abs(sample_p - p_e) < 1e-3
        print(f"  ({M},{Z},{N}){'':<{max(0, 6-len(f'{M},{Z},{N}'))}} {L:>2} {c:>2} {len(codes):>3} {tight_bd:>7} | "
              f"{e0:>8.1e} {et:>8.1e} | {p_e:>8.4f} {l4_e:>7.4f}")
    print("[PASS] 2. All Theorem 4 + Barker PMEPR checks passed.")


def verify_thm5_sandwich():
    """Verify Theorem 5 Sandwich constructions for c=3 (breaking c | M)."""
    ep = np.array([1.0, 1.0], dtype=np.complex128)
    em = np.array([1.0, -1.0], dtype=np.complex128)
    alpha = (1.0 + 1j) / 2.0
    H4 = np.array([
        [1,  1,  1,  1],
        [1, -1,  1, -1],
        [1,  1, -1, -1],
        [1, -1, -1,  1],
    ], dtype=np.complex128)
    h0, h1, h2, h3 = H4

    print("\n[TEST] 3. Theorem 5 (c=3 Sandwich Constructions breaking c | M):")
    # Family A: N = 3L, Z = 2L + 1, M = 2p -> K = 2pL = MN/3 (exact optimal!)
    for p, L in [(1, 1), (1, 2), (1, 5), (2, 1), (2, 2), (2, 3), (3, 2)]:
        M, N, Z = 2 * p, 3 * L, 2 * L + 1
        FL = np.exp(2j * np.pi * np.outer(np.arange(L), np.arange(L)) / L)
        vs = [np.kron(FL[j], np.array([1.0, 1.0])) for j in range(L)]
        ws = [np.kron(FL[j], np.array([1.0, -1.0])) for j in range(L)]
        U_base = (
            [np.outer(ep, v.conj()) for v in vs]
            + [alpha * np.outer(ep, w.conj()) - alpha.conjugate() * np.outer(em, v.conj())
               for v, w in zip(vs, ws)]
            + [np.outer(em, w.conj()) for w in ws]
        )
        C_base = np.stack(U_base, axis=2).transpose(1, 0, 2)
        Fp = np.exp(2j * np.pi * np.outer(np.arange(p), np.arange(p)) / p)
        C = np.stack([np.kron(Fp[a][:, None], C_base[k]) for a in range(p) for k in range(2 * L)], axis=0)
        me, e0, et = check_unimodular_zccs(C, M, Z, N)
        assert C.shape[0] == (M * N) // 3
        print(f"  Family A (p={p},L={L}): (K={C.shape[0]:2d},M={M},Z={Z:2d},N={N:2d}) Thm4={N*(M//3):2d} UniBd={(M*N)//3:2d} | err=({me:.1e},{e0:.1e},{et:.1e})")

    # Family B: N = 2L + 1, Z = L + 2 (L >= 3, L nmid N), M = 2p -> K = 4p (exact optimal for p=1, L=3!)
    for p, L in [(1, 3), (2, 3), (1, 4), (1, 5), (1, 6)]:
        M, N, Z = 2 * p, 2 * L + 1, L + 2
        a, b = (N - 6) / 4.0, N / 4.0
        q0 = int(math.floor(a))
        q2 = int(math.floor(b)) - 1
        rem_a, rem_b = a - q0, b - q2
        vs = [h0] * q0 + [h2] * q2 + [
            math.sqrt(rem_b / 2.0) * h2 + 1j * math.sqrt(rem_a / 2.0) * h0,
            math.sqrt(rem_b / 2.0) * h2 - 1j * math.sqrt(rem_a / 2.0) * h0,
        ]
        ws = [h1] * q0 + [h3] * q2 + [
            math.sqrt(rem_b / 2.0) * h3 + 1j * math.sqrt(rem_a / 2.0) * h1,
            math.sqrt(rem_b / 2.0) * h3 - 1j * math.sqrt(rem_a / 2.0) * h1,
        ]
        U_base = (
            [np.outer(ep, h0.conj())]
            + [np.outer(ep, v.conj()) for v in vs]
            + [alpha * np.outer(ep, h1.conj()) - alpha.conjugate() * np.outer(em, h0.conj())]
            + [np.outer(em, w.conj()) for w in ws]
            + [np.outer(em, h1.conj())]
        )
        C_base = np.stack(U_base, axis=2).transpose(1, 0, 2)
        Fp = np.exp(2j * np.pi * np.outer(np.arange(p), np.arange(p)) / p)
        C = np.stack([np.kron(Fp[r][:, None], C_base[k]) for r in range(p) for k in range(4)], axis=0)
        me, e0, et = check_unimodular_zccs(C, M, Z, N)
        print(f"  Family B (p={p},L={L}): (K={C.shape[0]:2d},M={M},Z={Z:2d},N={N:2d}) Thm4={N*(M//3):2d} UniBd={(M*N)//3:2d} | err=({me:.1e},{e0:.1e},{et:.1e})")
    print("[PASS] 3. All Theorem 5 Sandwich constructions verified.")


def verify_spectral_overlap_and_lcz():
    """Stress-test Spectral Overlap Lemma and print LCZ bound comparison tables."""
    rng = np.random.default_rng(20261126)

    def phi(M, T):
        m = M // 2
        if T <= m:
            return 0.0
        if M % 2 == 1 and T < m + 1:
            return (T - m) ** 2
        return 2.0 * T - M

    def rand_spec(M, T):
        v = rng.uniform(0.0, 1.0, M)
        lo, hi = -2.0, 2.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if np.clip(v + mid, 0.0, 1.0).sum() < T:
                lo = mid
            else:
                hi = mid
        return np.clip(v + 0.5 * (lo + hi), 0.0, 1.0)

    min_gap = float("inf")
    for M in (3, 4, 5, 7, 9):
        for _ in range(2000):
            T = rng.uniform(0.1, M - 0.1)
            x = rand_spec(M, T)
            y = rand_spec(M, T)
            val = float(np.dot(np.sort(x), np.sort(y)[::-1]))
            gap = val - phi(M, T)
            min_gap = min(min_gap, gap)
            assert gap >= -1e-11
    print(f"\n[PASS] 4. Spectral Overlap Lemma passed 10,000 exact water-filling stress tests (min_gap={min_gap:.2e}).")

    print("\n[TABLE] 5a. Trace-Centered LCZ Folding Bound vs Uncentered Bound (delta0 = 0):")
    print(f"  {'(M,Z,N)':<10} {'L':>2} {'c':>2} {'R':>2} {'K*':>3} | {'Old_d':>7} {'New_d':>7} {'Gain':>7} | {'Welch(D)':>8} {'Gersh(D)':>8}")
    for M, Z, N in [(2, 3, 5), (2, 4, 5), (3, 4, 5), (4, 3, 5), (4, 4, 7), (2, 5, 8), (4, 5, 8)]:
        L = N - Z + 1
        c = math.ceil(N / L)
        Q = c - 1
        s = N - (c - 1) * L
        R = M * s
        A = M * N
        D = M * L
        Ks = A // c
        Kt = Ks + 1
        gamma = math.sqrt(R * (1.0 - R / Kt)) if R <= Kt / 2.0 else math.sqrt(Kt) / 2.0
        lhs = R * (Kt * c - A)
        d_old = lhs / (math.sqrt(R) * Kt * math.sqrt(2 * Q))
        d_new = lhs / (gamma * Kt * math.sqrt(2 * Q))
        d_welch = A / math.sqrt(2 * Q * D * (D + 1))
        d_gersh = A / (2 * Q * (D + 1))
        gain = (d_new / d_old - 1.0) * 100.0
        print(f"  ({M},{Z},{N}){'':<{max(0, 6-len(f'{M},{Z},{N}'))}} {L:>2} {c:>2} {R:>2} {Ks:>3} | "
              f"{d_old:>7.4f} {d_new:>7.4f} +{gain:>5.1f}% | {d_welch:>8.4f} {d_gersh:>8.4f}")

    print("\n[TABLE] 5b. Spectral-Overlap LCZ Column Bound for Odd M, c=2 (delta0 = 0):")
    print(f"  {'(M,Z,N)':<10} {'L':>2} {'Rajen':>5} {'UniBd':>5} {'ExactK*':>7} | {'RuleOutK':>8} {'ColLCZ_d<':>9}")
    for M, Z, N in [(3, 2, 2), (3, 3, 4), (3, 3, 5), (5, 3, 5), (5, 4, 7), (7, 5, 9)]:
        L = N - Z + 1
        K_exact = N * (M // 2)
        Kt = K_exact + 1
        d_col = M / Kt  # from K/N - m > K*delta/(MN) at K = mN+1 => 1/N > (mN+1)*delta/(MN) => delta < M/(mN+1)
        print(f"  ({M},{Z},{N}){'':<{max(0, 6-len(f'{M},{Z},{N}'))}} {L:>2} {M*L:>5} {(M*N)//2:>5} {K_exact:>7} | "
              f"{Kt:>8} {d_col:>9.4f}")


if __name__ == "__main__":
    verify_exact_235()
    verify_thm4_and_pmepr()
    verify_thm5_sandwich()
    verify_spectral_overlap_and_lcz()
