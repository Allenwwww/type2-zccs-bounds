"""Generate exact step-curve data for Fig. 1 (LCZ bounds comparison) and an SVG preview.

Produces:
- fig_lcz_preview.svg : standalone high-resolution SVG preview (zero external dependencies)
- Prints exact pgfplots coordinates & threshold breakpoints for main.tex
"""
import math
import os


def exact_lcz_bounds(M, Z, N, delta, delta0=0.0):
    """Return integer upper bounds on K at given (delta0, delta)."""
    L = N - Z + 1
    c = math.ceil(N / L)
    Q = c - 1
    s = N - (c - 1) * L
    R = M * s
    A = M * N
    D = M * L
    beta2 = delta0 * delta0 + 2.0 * Q * delta * delta
    K_max_scan = M * N  # exact cap under delta0 = 0

    # 1) Uncentered folding bound
    k_uncent = 0
    for K in range(1, K_max_scan + 1):
        lhs = R * (K * c - A)
        rhs = math.sqrt(R) * math.sqrt(max(0.0, K * K * beta2 - K * delta0 * delta0))
        if lhs <= rhs + 1e-12:
            k_uncent = K
        else:
            break

    # 2) Theorem 6 (Trace-centered folding bound)
    k_thm6 = 0
    for K in range(1, K_max_scan + 1):
        lhs = R * (K * c - A)
        gamma = math.sqrt(R * (1.0 - R / K)) if R <= K / 2.0 else math.sqrt(K) / 2.0
        rhs = gamma * math.sqrt(max(0.0, K * K * beta2 - K * delta0 * delta0))
        if lhs <= rhs + 1e-12:
            k_thm6 = K
        else:
            break

    # 3) Theorem 7 (Spectral-overlap column bound, Z >= 2)
    def phi(M_val, T_val):
        m = M_val // 2
        if T_val <= m:
            return 0.0
        if M_val % 2 == 1 and T_val < m + 1:
            return (T_val - m) ** 2
        return 2.0 * T_val - M_val

    k_thm7 = 0
    for K in range(1, K_max_scan + 1):
        Lam = A + (K - 1) * delta0
        T = (M * K) / Lam
        if phi(M, T) <= (K * delta / Lam) ** 2 + 1e-12:
            k_thm7 = K
        else:
            break

    # 4) Welch-type bound (general energy-normalized)
    if A * A > D * beta2:
        k_welch = min(K_max_scan, int(math.floor(D * (A * A - delta0 * delta0) / (A * A - D * beta2) + 1e-12)))
    else:
        k_welch = K_max_scan

    # 5) Subset Gershgorin bound
    k_gersh = D if (2 * Q * (D + 1) * delta + D * delta0 < A - 1e-12) else K_max_scan

    return {
        "uncent": k_uncent,
        "thm6": k_thm6,
        "thm7": k_thm7,
        "welch": k_welch,
        "gersh": k_gersh,
    }


def compute_exact_breakpoints(M, Z, N, d_max=1.50):
    """Compute exact threshold deltas (delta0 = 0) where each integer bound jumps."""
    L = N - Z + 1
    c = math.ceil(N / L)
    Q = c - 1
    s = N - (c - 1) * L
    R = M * s
    A = M * N
    D = M * L
    m = M // 2
    res = {}

    # Uncentered folding
    pts = []
    for K in range(A // c + 1, A + 1):
        d = R * (K * c - A) / (math.sqrt(R) * K * math.sqrt(2 * Q))
        if d <= d_max:
            pts.append((d, K - 1, K))
    res["uncent"] = pts

    # Thm 6 (Trace-centered folding)
    pts = []
    for K in range(A // c + 1, A + 1):
        gamma = math.sqrt(R * (1.0 - R / K)) if R <= K / 2.0 else math.sqrt(K) / 2.0
        d = R * (K * c - A) / (gamma * K * math.sqrt(2 * Q))
        if d <= d_max:
            pts.append((d, K - 1, K))
    res["thm6"] = pts

    # Thm 7 (Spectral-overlap column bound, BOTH even and odd M!)
    pts = []
    for K in range(m * N + 1, A + 1):
        T = K / N
        if M % 2 == 1 and T < m + 1:
            phi_val = (T - m) ** 2
        else:
            phi_val = 2.0 * T - M
        # K ruled out iff phi_val > (K * d / A)^2 => d < A * sqrt(phi_val) / K
        d = A * math.sqrt(phi_val) / K
        if d <= d_max:
            pts.append((d, K - 1, K))
    # Verify monotonicity of breakpoints (checked analytically earlier)
    for i in range(1, len(pts)):
        assert pts[i][0] >= pts[i - 1][0] - 1e-12, f"Non-monotone Thm7 at ({M},{Z},{N}): {pts}"
    res["thm7"] = pts

    # Welch-type bound
    pts = []
    for K in range(D + 1, A + 1):
        d = A * math.sqrt((K - D) / (2.0 * Q * D * K))
        if d <= d_max:
            pts.append((d, K - 1, K))
    res["welch"] = pts

    # Subset Gershgorin
    d_g = A / (2.0 * Q * (D + 1))
    res["gersh"] = [(d_g, D, A)] if d_g <= d_max else []
    return res


def build_step_points(breakpoints, k0, d_max):
    coords = [(0.0, k0)]
    cur_k = k0
    for d, _k_lo, k_hi in breakpoints:
        if d > d_max:
            break
        coords.append((d, cur_k))
        coords.append((d, k_hi))
        cur_k = k_hi
    coords.append((d_max, cur_k))
    return coords


def render_svg(out_path):
    """Render a publication-style two-panel SVG preview matching main.tex pgfplots."""
    W, H = 840, 350
    panels = [
        {"M": 4, "Z": 4, "N": 5, "d_max": 1.35, "y_min": 5, "y_max": 12,
         "title": "(a) c = 3 Regime: (M,Z,N) = (4,4,5), K_max = 6",
         "curves": [
             ("thm7", "Spectral-overlap (Thm. 7)", "#d62728", "6,3", 2.0),
             ("welch", "Welch-type (Prop. 2)", "#7f7f7f", "3,3", 2.0),
             ("uncent", "Uncentered folding", "#ff7f0e", "5,2", 2.2),
             ("thm6", "Trace-centered (Thm. 6)", "#1f77b4", "", 2.8),
         ], "x0": 60, "pw": 340, "k_opt": 6},
        {"M": 3, "Z": 3, "N": 5, "d_max": 1.35, "y_min": 4, "y_max": 11,
         "title": "(b) c = 2 Odd-M Regime: (M,Z,N) = (3,3,5), K_max = 5",
         "curves": [
             ("welch", "Welch-type (Prop. 2)", "#7f7f7f", "3,3", 2.0),
             ("uncent", "Uncentered folding", "#ff7f0e", "5,2", 2.0),
             ("thm6", "Trace-centered (Thm. 6)", "#1f77b4", "6,3", 2.3),
             ("thm7", "Spectral-overlap (Thm. 7)", "#d62728", "", 2.8),
         ], "x0": 475, "pw": 340, "k_opt": 5},
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222;}</style>',
    ]

    y0, ph = 44, 240
    for p in panels:
        M, Z, N = p["M"], p["Z"], p["N"]
        d_max, y_min, y_max = p["d_max"], p["y_min"], p["y_max"]
        x0, pw = p["x0"], p["pw"]
        bps = compute_exact_breakpoints(M, Z, N, d_max)
        init = exact_lcz_bounds(M, Z, N, 0.0)

        def sx(x):
            return x0 + (x / d_max) * pw

        def sy(y):
            return y0 + ph - ((y - y_min) / (y_max - y_min)) * ph

        for yv in range(y_min, y_max + 1):
            yy = sy(yv)
            lines.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e8e8e8" stroke-width="1"/>')
            lines.append(f'<text x="{x0-8}" y="{yy+4:.1f}" font-size="11" text-anchor="end">{yv}</text>')
        for xv in [0.0, 0.3, 0.6, 0.9, 1.2]:
            xx = sx(xv)
            lines.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="#f0f0f0" stroke-width="1"/>')
            lines.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" font-size="11" text-anchor="middle">{xv:.1f}</text>')
        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#333" stroke-width="1.2"/>')
        lines.append(f'<text x="{x0+pw/2:.1f}" y="{y0-15}" font-size="12.5" font-weight="bold" text-anchor="middle">{p["title"]}</text>')
        lines.append(f'<text x="{x0+pw/2:.1f}" y="{y0+ph+38}" font-size="11.5" text-anchor="middle">Tail correlation bound delta (delta_0 = 0)</text>')
        lines.append(f'<text x="{x0-36}" y="{y0+ph/2:.1f}" font-size="11.5" text-anchor="middle" transform="rotate(-90 {x0-36} {y0+ph/2:.1f})">Upper bound on set size K</text>')

        y_opt = sy(p["k_opt"])
        lines.append(f'<line x1="{x0}" y1="{y_opt:.1f}" x2="{x0+pw}" y2="{y_opt:.1f}" stroke="#2ca02c" stroke-width="1.2" stroke-dasharray="2,3"/>')

        for key, _label, color, dash, sw in p["curves"]:
            pts = build_step_points(bps[key], init[key], d_max)
            clipped = [(x, min(y, y_max)) for x, y in pts]
            pt_str = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in clipped)
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(f'<polyline points="{pt_str}" fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr}/>')

        lx, ly = x0 + 8, y0 + 8
        lh = 16 * len(p["curves"]) + 10
        lines.append(f'<rect x="{lx}" y="{ly}" width="186" height="{lh}" fill="white" fill-opacity="0.93" stroke="#ccc" stroke-width="0.8"/>')
        for idx, (_, label, color, dash, sw) in enumerate(p["curves"]):
            cy = ly + 13 + idx * 16
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(f'<line x1="{lx+6}" y1="{cy-3}" x2="{lx+26}" y2="{cy-3}" stroke="{color}" stroke-width="{sw}"{dash_attr}/>')
            lines.append(f'<text x="{lx+32}" y="{cy}" font-size="10.5">{label}</text>')

    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    svg_path = os.path.join(out_dir, "fig_lcz_preview.svg")
    render_svg(svg_path)
    print(f"Wrote SVG preview: {svg_path}\n")

    for M, Z, N in [(2, 3, 5), (4, 4, 5), (3, 3, 5)]:
        print(f"=== Exact Breakpoints for (M={M}, Z={Z}, N={N}), d_max=1.35 ===")
        bps = compute_exact_breakpoints(M, Z, N, 1.35)
        init = exact_lcz_bounds(M, Z, N, 0.0)
        for k in ("welch", "uncent", "thm6", "thm7", "gersh"):
            pts = build_step_points(bps[k], init[k], 1.35)
            # Cross-verify midpoints against exact_lcz_bounds
            for i in range(0, len(pts) - 1, 2):
                x_mid = 0.5 * (pts[i][0] + pts[i + 1][0])
                if pts[i + 1][0] - pts[i][0] > 1e-4:
                    chk = exact_lcz_bounds(M, Z, N, x_mid)[k]
                    assert chk == pts[i][1], f"Mismatch for {k} at x={x_mid}: {chk} vs {pts[i][1]}"
            s_pts = " ".join(f"({x:.4f},{y})" for x, y in pts)
            print(f"  {k:<7}: {s_pts}")
        print()
