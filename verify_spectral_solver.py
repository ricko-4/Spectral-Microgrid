#!/usr/bin/env python3
"""Verification, benchmarks and figures for the spectral tie-line controller.

Runs the whole experiment suite and writes results/ (results.json, CSVs, PNG figures).
solver.cpp is compiled and driven from here, so every number in the write-up comes
from either this script or that binary.

What gets run:
  - accuracy and iteration counts of the rank-one secular solver against scipy.linalg.eigh
    (1000 independent + 1000 sequential perturbations, 6-node and 50-node Laplacians)
  - runtime scaling for N = 6 .. 500
  - disconnected-baseline suite (start lambda_2 = 0), float32 and float64
  - Monte Carlo over every single-edge fault x random pump loads x all controllers,
    equal budget of one tie, plus two unbudgeted reference controllers
  - scaled testbed (N = 24, 30): random, greedy lambda_2, effective-resistance greedy,
    voltage greedy, exhaustive oracle
  - soft-start inrush, freewheel diode, backward-Euler convergence checks
  - the 100 ms fault transient from the C++ plant model

Usage: python3 verify_spectral_solver.py [--out DIR] [--quick]
"""

import argparse, json, os, platform, shutil, subprocess, sys, tempfile, time
import numpy as np
import scipy
from scipy.linalg import eigh
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
    }
)
# same four colours in every figure
C_A, C_B, C_C, C_D = "#2a6fdb", "#e8590c", "#2f9e44", "#7048e8"


# ---- rank-one secular solver (python twin of the one in solver.cpp)
def secular_lambda2(lam, c, dw, tol=1e-6, maxit=12):
    """Second-smallest eigenvalue of L + dw a a^T given eigenpairs of L (lam ascending, c_k=(u_k^T a)^2).
    Safeguarded Newton on the pole-scaled secular function (see solver.cpp). Returns (value, iterations).
    """
    lam = np.asarray(lam, float)
    c = np.asarray(c, float)
    n = len(lam)
    active = c > 1e-14
    merge_tol = 1e-10 * (1 + lam[-1])
    poles, pole_w, all_eigs = [], [], []
    for k in range(n):
        if active[k]:
            if poles and lam[k] - poles[-1] <= merge_tol:
                poles[-1] = (poles[-1] * pole_w[-1] + lam[k] * c[k]) / (pole_w[-1] + c[k])
                pole_w[-1] += c[k]
                all_eigs.append(poles[-1])
            else:
                poles.append(lam[k])
                pole_w.append(c[k])
        else:
            all_eigs.append(lam[k])
    all_eigs.sort()
    n_poles = len(poles)
    weight_total = float(c[active].sum())
    if n_poles == 0 or dw == 0:
        return (all_eigs[1] if len(all_eigs) >= 2 else float(lam[1])), 0
    poles = np.array(poles)
    pole_w = np.array(pole_w)
    iter_count = [0]

    def root(j):
        if dw > 0:
            ia, ib = j, (j + 1 if j + 1 < n_poles else -1)
            lo = poles[j]
            hi = poles[ib] if ib >= 0 else poles[-1] + dw * weight_total
        else:
            ia, ib = (j - 1 if j > 0 else -1), j
            lo = poles[ia] if ia >= 0 else 0.0
            hi = poles[j]
        if hi - lo <= tol:
            return 0.5 * (lo + hi)
        mask = np.ones(n_poles, bool)
        if ia >= 0:
            mask[ia] = False
        if ib >= 0:
            mask[ib] = False
        poles_rest, w_rest = poles[mask], pole_w[mask]

        def g(x):
            A = x - poles[ia] if ia >= 0 else 1.0
            B = poles[ib] - x if ib >= 0 else 1.0
            gap = poles_rest - x
            sum_1 = float(np.sum(w_rest / gap))
            sum_sq = float(np.sum(w_rest / (gap * gap)))
            h = 1 + dw * sum_1
            dA = 1.0 if ia >= 0 else 0.0
            dB = -1.0 if ib >= 0 else 0.0
            val = A * B * h
            der = (dA * B + A * dB) * h + A * B * dw * sum_sq
            if ia >= 0:
                val += -dw * pole_w[ia] * B
                der += dw * pole_w[ia] * (-dB)
            if ib >= 0:
                val += dw * pole_w[ib] * A
                der += dw * pole_w[ib] * dA
            return val, der

        x = poles[j] + dw * pole_w[j]
        if not (lo < x < hi):
            x = 0.5 * (lo + hi)
        for _ in range(maxit):
            gx, gp = g(x)
            iter_count[0] += 1
            newton_step = gx / gp if gp != 0 else 0.0
            if gp != 0 and abs(newton_step) <= tol and lo < x - newton_step < hi:
                x -= newton_step
                break
            if (dw > 0) == (gx > 0):
                hi = x
            else:
                lo = x
            x_next = x - newton_step if gp != 0 else 0.5 * (lo + hi)
            if not (lo < x_next < hi):
                x_next = 0.5 * (lo + hi)
            x = x_next
            if hi - lo <= tol:
                break
        return x

    r1 = root(0)
    best = sorted(all_eigs[:2] + [r1])
    cand = best[1] if len(best) >= 2 else 0.0
    if (len(all_eigs) == 0 or r1 <= all_eigs[0]) and n_poles >= 2:
        r2 = root(1)
        cand = sorted(all_eigs[:2] + [r1, r2])[1]
    return cand, iter_count[0]


def all_roots_vectorised(lam, c, dw, iters=12):
    """Eigenvalue-only rank-one update (connected graph, dw > 0, all c_k > 0 for k >= 2): ALL N-1 non-trivial new
    eigenvalues by vectorised pole-scaled Newton, O(N^2) work per iteration.  Used only to time the cost of
    refreshing every eigenvalue (the eigenVECTOR/basis update needs the same O(N^2) order or more).
    """
    p = lam[1:]
    pc = c[1:]
    m = len(p)
    idx = np.arange(m)
    hasb = idx + 1 < m
    nxt = np.minimum(idx + 1, m - 1)
    lo = p.copy()
    hi = np.where(hasb, p[nxt], p[-1] + dw * pc.sum())
    mask = np.ones((m, m), bool)
    mask[idx, idx] = False
    mask[idx[hasb], idx[hasb] + 1] = False
    x = np.clip(p + dw * pc, lo + 1e-12 * (1 + lo), hi - 1e-12 * (1 + hi))
    for _ in range(iters):
        D = p[None, :] - x[:, None]
        W = np.where(mask, pc[None, :] / D, 0.0)
        so = W.sum(1)
        so2 = (W / D).sum(1)
        A = x - p
        B = np.where(hasb, p[nxt] - x, 1.0)
        dB = np.where(hasb, -1.0, 0.0)
        h = 1 + dw * so
        val = A * B * h - dw * pc * B + np.where(hasb, dw * pc[nxt] * A, 0.0)
        der = (B + A * dB) * h + A * B * dw * so2 - dw * pc * dB + np.where(hasb, dw * pc[nxt], 0.0)
        hi = np.where(val > 0, x, hi)
        lo = np.where(val > 0, lo, x)  # f increasing for dw > 0
        xn = x - val / der
        conv = np.abs(val / der) < 1e-11 * (1 + np.abs(x))  # already at the root: keep Newton point
        x = np.where(
            conv | ((xn >= lo) & (xn <= hi)), xn, 0.5 * (lo + hi)
        )  # safeguard -> bisection
    return x


# ------------------------------------------------------------------ graphs
EA = [0, 1, 2, 3, 0, 2, 2]
EB = [2, 3, 4, 5, 3, 3, 5]  # e13 e24 e35 e46 T14 T34 T36


def lap(n, edges, w):
    L = np.zeros((n, n))
    for (i, j), ww in zip(edges, w):
        L[i, i] += ww
        L[j, j] += ww
        L[i, j] -= ww
        L[j, i] -= ww
    return L


def microgrid6(rng):
    for _ in range(1000):
        w = np.array(
            [12 * (0.3 + 0.7 * rng.random()) for _ in range(4)]
            + [12.0 if rng.random() < 0.3 else 0.0 for _ in range(3)]
        )
        edges = list(zip(EA, EB))
        L = lap(6, edges, w)
        if eigh(L, eigvals_only=True)[1] > 0.05:
            return 6, edges, w, [(a, b) for a in range(6) for b in range(a + 1, 6)]
    raise RuntimeError


def microgrid50(rng):
    n = 50
    edges = [(i, (i + 1) % n) for i in range(n)]
    S = set(tuple(sorted(e)) for e in edges)
    while len(S) < n + 25:
        a, b = rng.integers(0, n, 2)
        if a != b:
            S.add((min(a, b), max(a, b)))
    edges = sorted(S)
    w = np.array([2 + 10 * rng.random() for _ in edges])
    return n, edges, w, [(a, b) for a in range(n) for b in range(a + 1, n)]


def random_perturbation(n, edges, w, allpairs, rng):
    """random edge (existing: dw in [-0.9w,+12]; absent pair: new link dw in [3.6,12]) -> (i,j,dw)."""
    eset = set(edges)
    absent_possible = len(eset) < len(allpairs)
    if rng.random() < 0.8 or not absent_possible:
        k = int(rng.integers(len(edges)))
        i, j = edges[k]
        dw = -0.9 * w[k] + (12 + 0.9 * w[k]) * rng.random()
    else:
        while True:
            i, j = allpairs[int(rng.integers(len(allpairs)))]
            if (i, j) not in eset:
                break
        dw = 12 * (0.3 + 0.7 * rng.random())
    return i, j, dw


def accuracy_suite(n, edges, w, allpairs, rng, n_trials=1000, sequential=False):
    w = w.copy()
    edges = list(edges)
    eidx = {e: k for k, e in enumerate(edges)}
    errs, rels, its, dws, t_sec, t_eig = [], [], [], [], [], []
    L = lap(n, edges, w)
    lam, U = eigh(L)
    for _ in range(n_trials):
        if not sequential:
            L = lap(n, edges, w)
            lam, U = eigh(L)
        i, j, dw = random_perturbation(n, edges, w, allpairs, rng)
        c = (U[i, :] - U[j, :]) ** 2
        t0 = time.perf_counter()
        val, it = secular_lambda2(lam, c, dw)
        t1 = time.perf_counter()
        a = np.zeros(n)
        a[i] = 1
        a[j] = -1
        Lnew = L + dw * np.outer(a, a)
        t2 = time.perf_counter()
        ref = eigh(Lnew, eigvals_only=True)[1]
        t3 = time.perf_counter()
        errs.append(abs(val - ref))
        rels.append(abs(val - ref) / ref)
        its.append(it)
        dws.append(dw)
        t_sec.append(t1 - t0)
        t_eig.append(t3 - t2)
        if sequential:
            L = Lnew
            lam, U = eigh(L)
            if (i, j) in eidx:
                w[eidx[(i, j)]] += dw
            else:
                edges.append((i, j))
                eidx[(i, j)] = len(edges) - 1
                w = np.append(w, dw)
    return dict(
        abs_err=np.array(errs),
        rel_err=np.array(rels),
        iters=np.array(its),
        dw=np.array(dws),
        t_secular_s=np.array(t_sec),
        t_eigh_s=np.array(t_eig),
    )


def summarise(r, n):
    it = r["iters"]
    ops_eigh = 9.0 * n**3  # analytic estimate, LAPACK symmetric eigensolver class
    ops_sec = 3.0 * n + it.mean() * 10.0 * n  # c_k from two rows of U + ~10 flops/pole/iteration
    return dict(
        n_trials=int(len(it)),
        max_abs_err=float(r["abs_err"].max()),
        max_rel_err=float(r["rel_err"].max()),
        median_rel_err=float(np.median(r["rel_err"])),
        iters_mean=float(it.mean()),
        iters_min=int(it.min()),
        iters_max=int(it.max()),
        iters_hist={int(k): int((it == k).sum()) for k in np.unique(it)},
        median_us_secular=float(np.median(r["t_secular_s"]) * 1e6),
        median_us_eigh=float(np.median(r["t_eigh_s"]) * 1e6),
        speedup_median=float(np.median(r["t_eigh_s"]) / np.median(r["t_secular_s"])),
        est_flops_eigh=ops_eigh,
        est_flops_secular=ops_sec,
        est_flop_ratio=ops_eigh / ops_sec,
    )


# ------------------------------------------------------------------ scaling benchmark
def scaling_suite(sizes, rng, reps=7):
    out = []
    for n in sizes:
        edges = [(i, (i + 1) % n) for i in range(n)]
        S = set(tuple(sorted(e)) for e in edges)
        while len(S) < n + max(3, n // 2):
            a, b = rng.integers(0, n, 2)
            if a != b:
                S.add((min(a, b), max(a, b)))
        edges = sorted(S)
        w = 2 + 10 * rng.random(len(edges))
        L = lap(n, edges, w)
        lam, U = eigh(L)
        i, j = edges[0]
        dw = 6.0
        a = np.zeros(n)
        a[i] = 1
        a[j] = -1
        Lnew = L + dw * np.outer(a, a)
        ts, te, tr, its = [], [], [], []
        for _ in range(reps):
            t0 = time.perf_counter()
            c = (U[i, :] - U[j, :]) ** 2
            val, it = secular_lambda2(lam, c, dw)
            ts.append(time.perf_counter() - t0)
            its.append(it)
            t0 = time.perf_counter()
            lam_ref = eigh(Lnew)
            te.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            allr = all_roots_vectorised(lam, (U[i, :] - U[j, :]) ** 2, dw)
            tr.append(time.perf_counter() - t0)
        ref = lam_ref[0]
        out.append(
            dict(
                n=int(n),
                t_secular_us=float(np.median(ts) * 1e6),
                t_eigh_us=float(np.median(te) * 1e6),
                t_allroots_us=float(np.median(tr) * 1e6),
                iters=int(np.median(its)),
                err_lambda2=float(abs(val - ref[1])),
                err_allroots_max=float(np.max(np.abs(np.sort(allr) - ref[1:]))),
            )
        )
    return out


# ------------------------------------------------------------------ C++ plant transients
def build_cpp(tmp):
    src = os.path.join(HERE, "solver.cpp")
    exe = os.path.join(tmp, "solver")
    subprocess.run(["g++", "-O2", "-std=c++17", "-o", exe, src], check=True)
    return exe


def run_transient(exe, **kw):
    args = [exe, "transient"]
    for k, v in kw.items():
        args += ["--" + k, str(v)]
    out = (
        subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip().splitlines()
    )
    hdr = out[0].split(",")
    data = np.array([[float(x) for x in l.split(",")] for l in out[1:]])
    return {h: data[:, i] for i, h in enumerate(hdr)}


def transient_metrics(T, t_event=20.0):
    t = T["t_ms"]
    post = t > t_event
    pre = (t > 15) & (t <= t_event)
    fin = t > 90
    m = {}
    for name in ("V5", "V6"):
        v = T[name]
        vpre, vfin = float(v[pre].mean()), float(v[fin].mean())
        vmin = float(v[post].min())
        imin = np.argmin(np.where(post, v, 1e9))
        band = 0.02 * max(abs(vfin), 1.0) + 0.1
        out_of = np.where(post & (np.abs(v - vfin) > band))[0]
        settle = float(t[out_of[-1]] + 0.1 - t_event) if len(out_of) else 0.0
        below = np.where(post & (v < 0.5))[0]
        m[name] = dict(
            pre_V=vpre,
            final_V=vfin,
            min_V=vmin,
            t_min_ms=float(t[imin]),
            dip_V=vpre - vmin,
            settle_ms_after_event=settle,
            first_below_0p5V_ms=float(t[below[0]] - t_event) if len(below) else None,
            time_below_9V_ms_total=float(0.1 * np.sum(post & (v < 9.0))),
        )
    ties = [(float(tt), int(f)) for tt, f in zip(t, T["fired"]) if f >= 0]
    names = {4: "T14", 5: "T34", 6: "T36"}
    m["tie_closures"] = [dict(t_ms=a, tie=names[b], after_event_ms=a - t_event) for a, b in ties]
    m["peak_tie_current_A"] = float(
        max(np.abs(T["I14"]).max(), np.abs(T["I34"]).max(), np.abs(T["I36"]).max())
    )
    m["peak_line_current_A"] = {k: float(np.abs(T[k]).max()) for k in ("I13", "I35", "I46")}
    m["ms_any_line_over_4p5A"] = float(
        0.1 * np.sum(np.max(np.abs(np.vstack([T["I13"], T["I24"], T["I35"], T["I46"]])), 0) > 4.5)
    )
    m["lines_open_at_end"] = [
        n
        for n, k in zip(("e13", "e24", "e35", "e46"), ("c13", "c24", "c35", "c46"))
        if T[k][-1] == 0
    ]
    dd = [float(tt) for tt, d in zip(t, T["detect"]) if d == 1 and tt > t_event]
    m["detect_ms"] = (dd[0] - t_event) if dd else None
    m["false_detections_before_event"] = int(
        sum(1 for tt, d in zip(t, T["detect"]) if d == 1 and tt <= t_event)
    )
    m["min_V6_negative_kickback_V"] = float(T["V6"][post].min())
    m["lambda2_min_after_event"] = float(T["lam2"][post].min())
    m["lambda2_final"] = float(T["lam2"][-1])
    tick = np.round(t * 10).astype(int) % 10 == 0
    lat = T["lat_us"][tick]
    m["controller_tick_latency_us_host"] = dict(
        median=float(np.median(lat)), p99=float(np.percentile(lat, 99)), max=float(lat.max())
    )
    return m


# ------------------------------------------------------------------ figures
def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_architecture(path):
    fig, ax = plt.subplots(figsize=(12.2, 6.6))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    def box(x, y, w, h, title, body, color, ls=1.55):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                fc="white",
                ec=color,
                lw=1.8,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (x, y + h - 0.42),
                w,
                0.42,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                fc=color,
                ec=color,
                lw=1.8,
            )
        )
        ax.text(
            x + w / 2,
            y + h - 0.21,
            title,
            ha="center",
            va="center",
            color="white",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.text(
            x + w / 2,
            y + (h - 0.42) / 2,
            body,
            ha="center",
            va="center",
            fontsize=8.8,
            linespacing=ls,
        )

    def arrow(p, q, label=None, rad=0.0, color="#444"):
        ax.add_patch(
            FancyArrowPatch(
                p,
                q,
                arrowstyle="-|>",
                mutation_scale=14,
                lw=1.5,
                color=color,
                connectionstyle=f"arc3,rad={rad}",
            )
        )
        if label:
            ax.text(
                (p[0] + q[0]) / 2,
                (p[1] + q[1]) / 2 + 0.17,
                label,
                ha="center",
                fontsize=8,
                color=color,
            )

    W, H, y1, y2 = 2.65, 1.95, 4.15, 1.25
    xs = [0.2, 3.2, 6.2, 9.2]
    box(
        xs[0],
        y1,
        W,
        H,
        "1  Plant (ODE, backward Euler)",
        r"$C_{bus}\,\dot V_i=\sum I_{in}-\sum I_{out}$"
        "\n"
        r"$L_p\,\dot I_p=V_6-I_pR_{L6}$"
        "\n"
        "6 nodes, 7 edges, 0.1 ms steps",
        C_A,
    )
    box(
        xs[1],
        y1,
        W,
        H,
        "2  Telemetry  (1 kHz)",
        r"$\tilde I_{ij}=I_{ij}+\mathcal{N}(0,\,8\ \mathrm{mA})$"
        "\n"
        "line status bits (open / closed)",
        C_A,
    )
    box(
        xs[2],
        y1,
        W,
        H,
        "3  Headroom weights",
        r"$w_{ij}=\frac{V_{nom}}{R_{ij}}\,\max\!\left(0,\,1-\frac{\tilde I_{ij}^{2}}{I_{max}^{2}}\right)$"
        "\n"
        r"closed tie: $w=12\ \mathrm{S}$",
        C_B,
        ls=2.3,
    )
    box(
        xs[3],
        y1,
        W,
        H,
        "4  Laplacian + eigenpairs",
        r"$L=D-W$"
        "\n"
        "over switch-connected nodes"
        "\n"
        r"Jacobi: $(\lambda_k,\,u_k)$, $\lambda_2$, $u_2$",
        C_B,
    )
    box(
        xs[3],
        y2,
        W,
        H,
        r"5  Fault detector + alarm",
        r"detect: $|\Delta I/\Delta t|$ jump or $\lambda_2$ drop"
        "\n"
        r"act while $\lambda_2<\lambda_{2,crit}$; release $+0.15$",
        C_D,
    )
    box(
        xs[2],
        y2,
        W,
        H,
        "6  Rank-one secular scoring",
        r"$f(\lambda)=1+\Delta w\sum_k\frac{(u_k^{T}a_e)^2}{\lambda_k-\lambda}=0$"
        "\n"
        r"safeguarded Newton, $\Delta w=12$ S",
        C_C,
        ls=2.3,
    )
    box(
        xs[1],
        y2,
        W,
        H,
        "7  Selection (joins first)",
        r"$e^\star=\arg\max_{e\in\{T14,T34,T36\}}\lambda_{2,new}(e)$"
        "\n"
        "components-joining ties first",
        C_C,
        ls=2.0,
    )
    box(
        xs[0],
        y2,
        W,
        H,
        "8  Tie-line gate",
        "soft-start gate closes $e^\\star$" "\n" r"$w_{e^\star}:0\to12$ S over 1 ms",
        C_C,
    )
    for i in range(3):
        arrow((xs[i] + W, y1 + H / 2), (xs[i + 1], y1 + H / 2))
    arrow((xs[3] + W / 2, y1), (xs[3] + W / 2, y2 + H))
    for i in (3, 2, 1):
        arrow((xs[i], y2 + H / 2), (xs[i - 1] + W, y2 + H / 2))
    arrow((xs[0] + W / 2, y2 + H), (xs[0] + W / 2, y1), label="topology change", color=C_C)
    ax.text(xs[3] + W / 2 + 0.12, (y1 + y2 + H) / 2, r"$\lambda_2$", fontsize=9, color="#444")
    ax.add_patch(
        FancyBboxPatch(
            (0.2, 0.15),
            11.65,
            0.62,
            boxstyle="round,pad=0.02,rounding_size=0.1",
            fc="#f4f4f6",
            ec="#999",
            lw=1.0,
        )
    )
    ax.text(
        6.02,
        0.46,
        r"Legacy path (both modes, hardware protection): branch thermal breaker opens a line if $|I_{ij}|>I_{max}=4.5$ A for 15 ms.   "
        r"Spectral mode adds steps 5-8; a freewheel diode clamps the pump inductor.",
        ha="center",
        va="center",
        fontsize=8.8,
    )
    ax.text(
        6.1,
        6.45,
        "Spectral Tie-Line Selection: ODE physics -> conductance-headroom weights -> rank-one secular solver -> tie-line selection",
        ha="center",
        fontsize=10.5,
        fontweight="bold",
    )
    save(fig, path)


def fig_scaling(sc, path, py_label):
    n = np.array([r["n"] for r in sc])
    a = np.array([r["t_eigh_us"] for r in sc])
    b = np.array([r["t_allroots_us"] for r in sc])
    c = np.array([r["t_secular_us"] for r in sc])
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.loglog(
        n, a, "o-", color=C_B, lw=2, label=r"full eigendecomposition  (scipy.linalg.eigh, $O(N^3)$)"
    )
    ax.loglog(
        n,
        b,
        "s-",
        color=C_D,
        lw=2,
        label=r"all $N$ eigenvalue roots of the rank-one update ($O(N^2)$)",
    )
    ax.loglog(
        n,
        c,
        "^-",
        color=C_A,
        lw=2,
        label=r"1-D secular root-finding for $\lambda_2$ only ($O(N)$ per Newton iteration)",
    )
    ax.axhline(1000, color="#666", ls="--", lw=1)
    ax.text(n[0], 1100, "1 ms control period", fontsize=8.5, color="#444")
    ax.set_xlabel(r"network size $N$ (nodes)")
    ax.set_ylabel(r"median wall-clock time per update ($\mu$s)")
    ax.set_title(r"Runtime scaling of the $\lambda_2$ update, $N=6$ to $%d$" % n[-1])
    ax.legend(frameon=False, fontsize=8.3, loc="upper left")
    ax.grid(True, which="both", alpha=0.18)
    note = (
        "Timed: the root-finding step only, given the eigenpairs of the current $L$.\n"
        r"Keeping those eigenpairs current is not $O(N)$: refreshing all eigenvalues is $O(N^2)$"
        "\n"
        r"(purple) and the eigenvector (basis) update is $O(N^2)$ or worse."
        "\n" + py_label
    )
    fig.text(0.5, -0.02, note, ha="center", va="top", fontsize=8.2, color="#333")
    save(fig, path)


def fig_accuracy(res, path):
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.2))
    cols = {"N=6": C_A, "N=50": C_B}
    ax = axs[0]
    for lab, r in res.items():
        e = np.maximum(r["rel_err"], 1e-17)
        ax.hist(
            np.log10(e),
            bins=40,
            alpha=0.65,
            color=cols[lab],
            label=f"{lab} (max {r['rel_err'].max():.1e})",
        )
    ax.axvline(-5, color="k", ls="--", lw=1.2)
    ax.text(-5.15, ax.get_ylim()[1] * 0.92, r"spec limit $10^{-5}$", ha="right", fontsize=8.5)
    ax.set_xlabel(
        r"$\log_{10}\,|\lambda_{2,\mathrm{rank\text{-}1}}-\lambda_{2,\mathrm{exact}}|\,/\,\lambda_{2,\mathrm{exact}}$"
    )
    ax.set_ylabel("count (1,000 perturbations each)")
    ax.set_title(r"(a) Relative error of $\lambda_2$ vs. scipy.linalg.eigh")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax = axs[1]
    ks = sorted(set(np.concatenate([r["iters"] for r in res.values()]).tolist()))
    wd = 0.38
    for off, (lab, r) in zip((-wd / 2, wd / 2), res.items()):
        cnt = [int((r["iters"] == k).sum()) for k in ks]
        ax.bar(
            np.array(ks) + off,
            cnt,
            wd,
            color=cols[lab],
            label=f"{lab} (mean {r['iters'].mean():.2f}, max {r['iters'].max()})",
        )
    ax.set_xticks(ks)
    ax.set_xlabel("Newton-Raphson iterations (function evaluations)")
    ax.set_ylabel("count")
    ax.set_title("(b) Measured iterations to tolerance $10^{-6}$")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    ax = axs[2]
    for lab, r in res.items():
        ax.scatter(
            r["dw"], np.maximum(r["abs_err"], 1e-17), s=7, alpha=0.45, color=cols[lab], label=lab
        )
    ax.set_yscale("log")
    ax.set_xlabel(r"edge-weight change $\Delta w$ (S)")
    ax.set_ylabel(r"$|\lambda_{2,\mathrm{rank\text{-}1}}-\lambda_{2,\mathrm{exact}}|$")
    ax.set_title(r"(c) Absolute error vs. perturbation size")
    ax.legend(frameon=False, fontsize=8.5, markerscale=2)
    fig.tight_layout()
    save(fig, path)


def fig_transient(Tb, Ts, mb, ms, path, subtitle):
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.8), sharey=True)
    for ax, T, m, ttl in (
        (axs[0], Tb, mb, "Legacy thermal breaker (Mode 0)"),
        (axs[1], Ts, ms, "Spectral Tie-Line Selection (Mode 1)"),
    ):
        t = T["t_ms"]
        ax.axvline(20, color="#555", ls="--", lw=1.1)
        ax.axhline(9.0, color="#999", ls=":", lw=1.2)
        ax.text(99, 9.12, "9 V brownout", ha="right", fontsize=8, color="#666")
        ax.plot(t, T["V5"], color=C_A, lw=1.9, label=r"$V_5$ critical load")
        ax.plot(t, T["V6"], color=C_B, lw=1.9, label=r"$V_6$ pump bus")
        for tt, f in zip(t, T["fired"]):
            if f >= 0:
                ax.axvline(tt, color=C_C, lw=1.3)
                ax.text(
                    tt + 0.7,
                    0.4 + 0.9 * (int(f) - 4),
                    ["T14", "T34", "T36"][int(f) - 4] + " closes",
                    color=C_C,
                    fontsize=8,
                    rotation=90,
                    va="bottom",
                )
        ax.set_title(ttl)
        ax.set_xlabel("time (ms)")
        ax.set_xlim(0, 100)
        ax.set_ylim(-4.5, 13.5)
        ax.grid(alpha=0.15)
        v6, v5 = m["V6"], m["V5"]
        txt = (
            rf"$V_5$: {v5['pre_V']:.2f} V pre-fault, min {v5['min_V']:.2f} V, final {v5['final_V']:.2f} V"
            "\n"
            rf"$V_6$: {v6['pre_V']:.2f} V pre-fault, min {v6['min_V']:.2f} V, final {v6['final_V']:.2f} V"
            "\n"
            + (
                f"first tie closure {m['tie_closures'][0]['after_event_ms']:+.1f} ms after fault"
                if m["tie_closures"]
                else "no tie closure"
            )
        )
        if m.get("detect_ms") is not None:
            ax.axvline(20 + m["detect_ms"], color="#7c3aed", lw=1.0, ls="-.")
            ax.text(
                20 + m["detect_ms"] + 0.7,
                12.3,
                "fault detected",
                color="#7c3aed",
                fontsize=8,
                rotation=90,
                va="top",
            )
        ax.text(
            0.98,
            0.04,
            txt,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            bbox=dict(fc="white", ec="#bbb", boxstyle="round,pad=0.3"),
        )
    axs[0].set_ylabel("bus voltage (V)")
    axs[0].legend(frameon=False, loc="lower left", fontsize=8.5)
    axs[0].text(20.8, 12.55, "pump surge + e24 fault", fontsize=8, color="#444")
    fig.suptitle(subtitle, fontsize=10.5, y=1.02)
    fig.tight_layout()
    save(fig, path)


# ------------------------------------------------------------------ disconnected-baseline suite (lambda_2 = 0 at start)
def _lap_edges(n, edges):
    L = np.zeros((n, n))
    for i, j, w in edges:
        L[i, i] += w
        L[j, j] += w
        L[i, j] -= w
        L[j, i] -= w
    return L


def disconnected_cases(rng, n_each=(400, 300, 300)):
    """(L, p, q, dw) with lambda_2(L) = 0.  A: two feeders + a joining tie.  B: weight change inside a component (lambda_2 stays 0).
    C: random 6-node graphs with 2-3 components, random rank-one edge between random nodes."""
    cases = []
    feeders = [(0, 2), (2, 4), (1, 3), (3, 5)]
    for k in range(n_each[0] + n_each[1]):
        L = _lap_edges(6, [(i, j, 12 * (0.3 + 0.7 * rng.random())) for i, j in feeders])
        if k < n_each[0]:
            p, q = [(0, 3), (2, 3), (2, 5)][rng.integers(3)]
            dw = 12.0
        else:
            i, j = feeders[rng.integers(4)]
            p, q = i, j
            w = -L[i, j]
            dw = -0.9 * w + (12 + 0.9 * w) * rng.random()
        cases.append((L, p, q, dw, "A_join" if k < n_each[0] else "B_intra"))
    for k in range(n_each[2]):
        nc = int(rng.integers(2, 4))
        lab = rng.integers(0, nc, 6)
        while len(set(lab)) < 2:
            lab = rng.integers(0, nc, 6)
        edges = [
            (i, j, 12 * (0.2 + rng.random()))
            for i in range(6)
            for j in range(i + 1, 6)
            if lab[i] == lab[j] and rng.random() < 0.7
        ]
        L = _lap_edges(6, edges)
        p, q = rng.choice(6, 2, replace=False)
        dw = 12 * (0.3 + 0.7 * rng.random())
        cases.append((L, int(p), int(q), dw, "C_random"))
    return cases


def disconnected_suite(exe32, exe64, rng):
    cases = disconnected_cases(rng)
    inp = [str(len(cases))]
    ref = []
    for L, p, q, dw, _ in cases:
        inp.append("6")
        inp += [" ".join(f"{x:.17g}" for x in r) for r in L]
        inp.append(f"{p} {q} {dw:.17g}")
        a = np.zeros(6)
        a[p] = 1
        a[q] = -1
        l0 = eigh(L, eigvals_only=True)
        lam1 = eigh(L + dw * np.outer(a, a), eigvals_only=True)
        ref.append((l0[1], lam1[1]))
    ref = np.array(ref)
    text = "\n".join(inp) + "\n"
    out = {}
    for tag, exe in (("float32", exe32), ("float64", exe64)):
        r = subprocess.run(
            [exe, "secbatch"], input=text, capture_output=True, text=True, check=True
        ).stdout.split()
        v = np.array(r, float).reshape(-1, 3)
        err = np.abs(v[:, 0] - ref[:, 1])
        out[tag] = dict(abs_err=err, iters=v[:, 1].astype(int), sweeps=v[:, 2].astype(int))
    kinds = np.array([c[4] for c in cases])
    summ = dict(n=len(cases), start_lambda2_max=float(ref[:, 0].max()))
    for tag, o in out.items():
        summ[tag] = dict(
            max_abs_err=float(o["abs_err"].max()),
            median_abs_err=float(np.median(o["abs_err"])),
            iters_mean=float(o["iters"].mean()),
            iters_max=int(o["iters"].max()),
            jacobi_sweeps_mean=float(o["sweeps"].mean()),
            jacobi_sweeps_max=int(o["sweeps"].max()),
            by_kind={
                k: dict(
                    max_abs_err=float(o["abs_err"][kinds == k].max()), n=int((kinds == k).sum())
                )
                for k in sorted(set(kinds))
            },
        )
    summ["lambda2_exact_after"] = {
        k: dict(min=float(ref[kinds == k, 1].min()), max=float(ref[kinds == k, 1].max()))
        for k in sorted(set(kinds))
    }
    return summ, out, ref[:, 1], kinds


def fig_disconnected(out, ref, kinds, path):
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.2))
    cols = {"A_join": C_A, "B_intra": C_B, "C_random": C_C}
    ax = axs[0]
    for k, c in cols.items():
        m = kinds == k
        ax.scatter(
            ref[m],
            out["float32"]["abs_err"][m] + 1e-12,
            s=8,
            alpha=0.5,
            color=c,
            label={
                "A_join": "A: feeder pair + joining tie",
                "B_intra": "B: weight change inside a feeder (stays 0)",
                "C_random": "C: random 2-3 component graphs",
            }[k],
        )
    ax.set_yscale("log")
    ax.set_xlabel(r"exact $\lambda_{2,\mathrm{new}}$ (scipy.linalg.eigh)")
    ax.set_ylabel(r"$|\lambda_{2,\mathrm{C++}}-\lambda_{2,\mathrm{eigh}}|$  (float32)")
    ax.set_title(r"(a) Start graph has $\lambda_2=0$: error vs. exact value")
    ax.legend(frameon=False, fontsize=7.5, markerscale=2)
    ax = axs[1]
    for tag, c in (("float32", C_A), ("float64", C_D)):
        e = np.maximum(out[tag]["abs_err"], 1e-17)
        ax.hist(
            np.log10(e),
            bins=40,
            alpha=0.6,
            color=c,
            label=f"{tag}  (max {out[tag]['abs_err'].max():.1e})",
        )
    ax.set_xlabel(r"$\log_{10}\,|\lambda_{2,\mathrm{C++}}-\lambda_{2,\mathrm{eigh}}|$")
    ax.set_ylabel("count")
    ax.set_title("(b) Absolute error distribution")
    ax.legend(frameon=False, fontsize=8.5)
    ax = axs[2]
    ks = sorted(set(out["float32"]["iters"].tolist()))
    wd = 0.38
    for off, tag, c in ((-wd / 2, "float32", C_A), (wd / 2, "float64", C_D)):
        it = out[tag]["iters"]
        ax.bar(
            np.array(ks) + off,
            [int((it == k).sum()) for k in ks],
            wd,
            color=c,
            label=f"{tag} (mean {it.mean():.2f}, max {it.max()})",
        )
    ax.set_xticks(ks)
    ax.set_xlabel("Newton iterations")
    ax.set_ylabel("count")
    ax.set_title("(c) Iterations, disconnected start")
    ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle(
        "Spectral Tie-Line Selection: rank-one secular solver on disconnected baselines (1,000 cases, C++ vs scipy.linalg.eigh)",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, path)


# ------------------------------------------------------------------ Monte Carlo sweeps (C++ plant)
# Equal budget of ONE tie for every selecting controller; two unbudgeted references (spectral with unlimited ties, close all three ties).
MODES = {
    0: "Legacy thermal breaker (0 ties)",
    1: "Spectral, 1 tie",
    2: "Random tie, 1 tie",
    3: "Brute-force ODE (40 ms, V5+V6), 1 tie",
    4: "Oracle (recovery metric, 80 ms), 1 tie",
    5: "Spectral, unlimited (ref.)",
    6: "Close all 3 ties (ref.)",
}
FAULTS = {0: "e13", 1: "e24", 2: "e35", 3: "e46"}
BUDGETED = [1, 2, 3, 4]


def run_sweep(exe, n, seed=12345, **kw):
    import io, pandas as pd

    args = [exe, "sweep", "--n", str(n), "--seed", str(seed)]
    for k, v in kw.items():
        args += ["--" + k, str(v)]
    return pd.read_csv(
        io.StringIO(subprocess.run(args, check=True, capture_output=True, text=True).stdout)
    )


def corr(x, y):
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() < 1e-12 or y.std() < 1e-12:
        return dict(r=None, R2=None, rho=None, n=int(len(x)))
    r = float(np.corrcoef(x, y)[0, 1])
    return dict(r=r, R2=r * r, rho=float(spearmanr(x, y)[0]), n=int(len(x)))


def sweep_tables(d):
    d = d.copy()
    d["rec_V6"] = d.V6_final >= 0.8 * d.V6_pre
    d["rec_V5"] = d.V5_final >= 0.9 * d.V5_pre
    d["rec"] = d.rec_V5 & d.rec_V6
    tab = []
    for f in range(4):
        for m in range(7):
            g = d[(d.fault == f) & (d["ctrl"] == m)]
            det = g[g.detect_ms >= 0]
            ft = g[g.first_tie_ms >= 0]
            tab.append(
                dict(
                    fault=FAULTS[f],
                    ctrl=m,
                    mode=MODES[m],
                    n=len(g),
                    V5_final=float(g.V5_final.mean()),
                    V6_final=float(g.V6_final.mean()),
                    V6_final_p10=float(g.V6_final.quantile(0.1)),
                    rec_both=float(g.rec.mean()),
                    rec_V5=float(g.rec_V5.mean()),
                    rec_V6=float(g.rec_V6.mean()),
                    ties_closed=float(g.n_ties.mean()),
                    peak_tie_A=float(g.peak_tie_A.mean()),
                    peak_tie_A_max=float(g.peak_tie_A.max()),
                    ms_over_imax=float(g.ms_over_imax.mean()),
                    detected=float(len(det) / len(g)),
                    detect_ms=float(det.detect_ms.mean()) if len(det) else None,
                    first_tie_ms=float(ft.first_tie_ms.mean()) if len(ft) else None,
                )
            )
    return d, tab


def detection_consistency(d):
    """Same seed per (fault, load) and the detector sees the same noisy currents until the first action, so the FIRST detection time must be identical across controllers."""
    g = d.groupby(["fault", "isurge"]).detect_ms.nunique()
    return dict(
        groups=int(len(g)),
        groups_with_differing_first_detection=int((g > 1).sum()),
        false_detections_before_fault=int(d.false_det.sum()),
        runs_never_detected=int((d.detect_ms < 0).sum()),
        mean_first_detection_ms=float(d[d.detect_ms >= 0].detect_ms.mean()),
    )


def lambda2_correlation(d):
    res = {}
    for scope, sel in (
        ("spectral_1_tie", d[d["ctrl"] == 1]),
        ("all_closing_controllers", d[d["ctrl"] > 0]),
        ("spectral_unlimited", d[d["ctrl"] == 5]),
    ):
        e = {}
        for f in range(4):
            g = sel[sel.fault == f]
            e[FAULTS[f]] = dict(V5=corr(g.lam2_post, g.V5_final), V6=corr(g.lam2_post, g.V6_final))
        e["pooled"] = dict(
            V5=corr(sel.lam2_post, sel.V5_final), V6=corr(sel.lam2_post, sel.V6_final)
        )
        live = sel[sel.fault != 2]
        e["pooled_excluding_e35"] = dict(
            V5=corr(live.lam2_post, live.V5_final), V6=corr(live.lam2_post, live.V6_final)
        )
        res[scope] = e
    return res


def fig_lambda2_voltage(d, cor, path):
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.8))
    fc = {0: C_A, 1: C_B, 2: "#868e96", 3: C_C}
    sel = d[d["ctrl"] > 0]
    for ax, col, lab in (
        (axs[0], "V5_final", r"final $V_5$ (V)"),
        (axs[1], "V6_final", r"final $V_6$ (V)"),
    ):
        for f in range(4):
            g = sel[sel.fault == f]
            ax.scatter(
                g.lam2_post, g[col], s=9, alpha=0.45, color=fc[f], label=f"fault {FAULTS[f]}"
            )
        c = corr(sel.lam2_post, sel[col])
        k = "V5" if col == "V5_final" else "V6"
        cs = cor["spectral_1_tie"]["pooled"][k]
        ax.set_xlabel(r"post-closure $\lambda_2$ (S)")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.15)
        ax.set_title(rf"{'(a)' if k == 'V5' else '(b)'} $\lambda_2$ vs. {lab[6:-4]}")
        f_ = lambda q: (
            "n/a"
            if q["r"] is None
            else f"Pearson r={q['r']:+.2f} (R²={q['R2']:.2f}), Spearman ρ={q['rho']:+.2f}"
        )
        ax.text(
            0.02,
            0.97,
            f"all closing controllers (n={c['n']}):\n  {f_(c)}\nspectral, 1 tie (n={cs['n']}):\n  {f_(cs)}",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            bbox=dict(fc="white", ec="#bbb", boxstyle="round,pad=0.3"),
        )
    axs[0].legend(frameon=False, fontsize=8.5, loc="center right", markerscale=2)
    fig.suptitle(
        r"Does $\lambda_2$ predict voltage?  Every single-edge fault x random pump load (2-10 A) x 6 closing controllers, C++ ODE plant",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, path)


def fig_controllers(tab, path):
    import pandas as pd

    t = pd.DataFrame(tab)
    fig, axs = plt.subplots(1, 3, figsize=(14.4, 4.6))
    mc = ["#999999", C_D, "#868e96", C_B, "#111111", "#c4b5fd", C_C]
    wd = 0.12
    for ax, col, ttl, yl in (
        (
            axs[0],
            "rec_both",
            "(a) Recovered fraction (V5 >= 90 %, V6 >= 80 % of pre-fault)",
            "fraction of runs",
        ),
        (axs[1], "V6_final", r"(b) Mean final $V_6$ (pump bus)", "V"),
        (axs[2], "peak_tie_A", "(c) Mean peak tie-line current", "A"),
    ):
        for k in range(7):
            ax.bar(
                np.arange(4) + (k - 3) * wd,
                [
                    float(t[(t.fault == FAULTS[f]) & (t["ctrl"] == k)][col].iloc[0])
                    for f in range(4)
                ],
                wd,
                color=mc[k],
                label=MODES[k],
                hatch="//" if k in (5, 6) else None,
                edgecolor="white" if k not in (5, 6) else "#555",
            )
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"fault {FAULTS[f]}" for f in range(4)])
        ax.set_title(ttl, fontsize=9.5)
        ax.set_ylabel(yl)
    axs[0].legend(frameon=False, fontsize=6.8, loc="upper left", bbox_to_anchor=(0, 1.0))
    axs[0].set_ylim(0, 1.6)
    fig.suptitle(
        "Spectral Tie-Line Selection vs. baselines at an EQUAL BUDGET of one tie (hatched bars: unbudgeted references), C++ ODE plant",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, path)


# ------------------------------------------------------------------ engineering-log validation (v1 / v2 / v3)
def rk4_demo(rline, h=1e-4, tend=3e-3, ties_closed=True):
    """Explicit RK4 on the same 6-bus RC network with ties T34 closed (v2 failure case). Returns time, V array (may blow up)."""
    EA = [0, 1, 2, 3, 0, 2, 2]
    EB = [2, 3, 4, 5, 3, 3, 5]
    Wt = 12.0
    C = 1e-3
    g = np.array([1 / rline] * 4 + [0.0, Wt if ties_closed else 0.0, 0.0])
    G = np.zeros((6, 6))
    for e in range(7):
        i, j = EA[e], EB[e]
        G[i, i] += g[e]
        G[j, j] += g[e]
        G[i, j] -= g[e]
        G[j, i] -= g[e]
    G[0, 0] += 1 / 0.15
    G[1, 1] += 1 / 0.15
    G[4, 4] += 1 / 6.0
    b = np.array([12 / 0.15, 12 / 0.15, 0, 0, 0, 0])
    f = lambda V: (b - G @ V) / C
    V = np.full(6, 6.0)
    out = [V.copy()]
    for _ in range(int(round(tend / h))):
        k1 = f(V)
        k2 = f(V + 0.5 * h * k1)
        k3 = f(V + 0.5 * h * k2)
        k4 = f(V + h * k3)
        V = V + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(V.copy())
        if not np.all(np.isfinite(V)) or np.abs(V).max() > 1e12:
            break
    rho = float(np.abs(np.linalg.eigvals(G / C)).max()) * h
    return np.arange(len(out)) * h * 1e3, np.array(out), rho


def be_convergence(exe):
    """Backward-Euler step-size error against a 40-sub-step reference (default is nsub = 5). Errors are on the voltages, the peak tie current and V6's minimum."""
    ref = run_transient(exe, mode=1, rline=1.0, noise=0, nsub=40, tend=100)
    pk = lambda T: float(
        max(np.abs(T["I14"]).max(), np.abs(T["I34"]).max(), np.abs(T["I36"]).max())
    )
    v6min = lambda T: float(T["V6"][T["t_ms"] > 20].min())
    rows = []
    for ns in (1, 2, 3, 5, 10, 20):
        T = run_transient(exe, mode=1, rline=1.0, noise=0, nsub=ns, tend=100)
        rows.append(
            dict(
                nsub=ns,
                max_err_V=float(
                    max(np.abs(T[k] - ref[k]).max() for k in ("V1", "V2", "V3", "V4", "V5", "V6"))
                ),
                max_err_V5V6_after_event=float(
                    max(np.abs(T[k] - ref[k])[T["t_ms"] > 20].max() for k in ("V5", "V6"))
                ),
                peak_tie_A=pk(T),
                peak_tie_A_ref=pk(ref),
                V6_min=v6min(T),
                V6_min_ref=v6min(ref),
                V6_final=float(T["V6"][-1]),
                V6_final_ref=float(ref["V6"][-1]),
            )
        )
    return rows


def softstart_study(exe):
    out = {}
    ramps = [0, 0.25, 0.5, 1.0, 2.0]
    T = {}
    for r in ramps:
        T[r] = run_transient(exe, mode=1, noise=1, ramp=r, tend=100)
        m = transient_metrics(T[r])
        out[str(r)] = dict(
            peak_tie_A=m["peak_tie_current_A"],
            V6_min=m["V6"]["min_V"],
            V6_final=m["V6"]["final_V"],
            V5_final=m["V5"]["final_V"],
            first_tie_ms=m["tie_closures"][0]["after_event_ms"] if m["tie_closures"] else None,
        )
    nodi = run_transient(exe, mode=0, noise=1, diode=0, tend=100)
    di = run_transient(exe, mode=0, noise=1, diode=1, tend=100)
    out["diode"] = dict(
        V6_min_without=float(nodi["V6"][nodi["t_ms"] > 20].min()),
        V6_min_with=float(di["V6"][di["t_ms"] > 20].min()),
    )
    return out, T, nodi, di


def fig_softstart(T, nodi, di, study, path):
    fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.4))
    t0 = T[0]["t_ms"]
    ax = axs[0]
    for r, c in ((0, C_B), (1.0, C_C)):
        ax.plot(
            T[r]["t_ms"],
            np.abs(T[r]["I34"]),
            color=c,
            lw=1.8,
            label=("instant closure" if r == 0 else "soft start (1 ms ramp)")
            + f": peak {study[str(r)]['peak_tie_A']:.1f} A",
        )
    ax.set_xlim(18, 40)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel(r"$|I_{T34}|$ (A)")
    ax.set_title("(a) Tie-line inrush at closure")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.15)
    ax = axs[1]
    rs = [0, 0.25, 0.5, 1.0, 2.0]
    ax.bar(range(len(rs)), [study[str(r)]["peak_tie_A"] for r in rs], color=[C_B] + [C_C] * 4)
    for i, r in enumerate(rs):
        ax.text(
            i,
            study[str(r)]["peak_tie_A"] + 0.6,
            f"{study[str(r)]['peak_tie_A']:.1f}",
            ha="center",
            fontsize=8.5,
        )
    ax.set_xticks(range(len(rs)))
    ax.set_xticklabels(["0\n(instant)"] + [f"{r}" for r in rs[1:]])
    ax.set_xlabel("ramp time (ms)")
    ax.set_ylabel("peak tie current (A)")
    ax.set_title("(b) Peak inrush vs. ramp time (measured)")
    ax = axs[2]
    ax.plot(
        nodi["t_ms"],
        nodi["V6"],
        color=C_B,
        lw=1.8,
        label=f"no freewheel diode: min {study['diode']['V6_min_without']:.2f} V",
    )
    ax.plot(
        di["t_ms"],
        di["V6"],
        color=C_C,
        lw=1.8,
        label=f"freewheel diode: min {study['diode']['V6_min_with']:.2f} V",
    )
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xlim(18, 40)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel(r"$V_6$ (V)")
    ax.set_title(r"(c) Pump-bus kickback after e24 opens (legacy mode)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(alpha=0.15)
    fig.suptitle(
        "Engineering log v3: soft-start tie closure and freewheel diode, measured on the C++ ODE plant",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, path)


def fig_iterlog(bench, rk, bec, path):
    fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.4))
    ax = axs[0]
    ks = list(range(16))
    wd = 0.4
    ax.bar(
        np.array(ks) - wd / 2,
        bench["v1"]["iter_hist"],
        wd,
        color=C_B,
        label=f"v1: plain Newton on f ({bench['v1']['cap_hits']} / {bench['n_trials']} hit the 12-iteration cap)",
    )
    ax.bar(
        np.array(ks) + wd / 2,
        bench["v3"]["iter_hist"],
        wd,
        color=C_C,
        label=f"v3: pole-scaled g + bracket ({bench['v3']['cap_hits']} hit the cap)",
    )
    ax.set_xlim(1.5, 12.8)
    ax.set_xlabel("Newton iterations (12 = cap)")
    ax.set_ylabel("count (float32, 1,000 trials)")
    ax.set_title("(a) v1 -> v3: secular root finding")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axs[1]
    for (t, V, rho), (lab, c) in zip(
        rk,
        (
            ("explicit RK4, $R_{ij}=1.0\\ \\Omega$", C_A),
            ("explicit RK4, $R_{ij}=0.1\\ \\Omega$", C_B),
        ),
    ):
        y = np.maximum(np.abs(V[:, 5]) if V.shape[0] > 1 else [1], 1e-3)
        ax.semilogy(
            t,
            y,
            color=c,
            lw=1.8,
            label=f"{lab}: $h\\lambda_{{max}}$={rho:.2f}"
            + (" (stable)" if rho < 2.78 else " (diverges)"),
        )
    ax.set_xlabel("time (ms)")
    ax.set_ylabel(r"$|V_6|$ (V), tie T34 closed")
    ax.set_title("(b) v2: RK4 at 0.1 ms is stiffness-limited")
    ax.legend(frameon=False, fontsize=8)
    ax = axs[2]
    ax.loglog(
        [r["nsub"] for r in bec], [max(r["max_err_V"], 1e-9) for r in bec], "o-", color=C_C, lw=1.8
    )
    ax.set_xlabel("backward-Euler sub-steps per 0.1 ms")
    ax.set_ylabel("max |V - V_ref| over 100 ms (V)")
    ax.set_title("(c) v2: backward-Euler convergence (ref: 40 sub-steps)")
    ax.grid(alpha=0.2, which="both")
    fig.suptitle(
        "Engineering iterations log: validation of v1 (Newton bracket), v2 (stiff integrator) and the v3 plant",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, path)


# ------------------------------------------------------------------ scaled testbed: N = 24 / 30 nodes, k of M ties (DC steady state)
from itertools import combinations
from scipy.stats import spearmanr


class Testbed:
    """F radial feeders of Lf nodes (12 V source behind 0.15 ohm at each head, line 2 S, random resistive loads 0.05-0.35 S), joined by an
    always-closed ring of 'backbone' ties between feeder heads' neighbours, plus M standby ties (6 S) between nodes of different feeders.
    A random line is severed; the controller may close k standby ties. Evaluation is the exact DC steady state (linear solve), not an ODE.
    """

    def __init__(self, F, Lf, M, rng):
        self.F, self.Lf, self.N = F, Lf, F * Lf
        N = self.N
        self.rng = rng
        self.lines = [(f * Lf + i, f * Lf + i + 1) for f in range(F) for i in range(Lf - 1)]
        self.g_line = 2.0
        self.g_tie = 6.0
        self.g_src = 1 / 0.15
        self.V0 = 12.0
        self.src = np.zeros(N)
        self.src[[f * Lf for f in range(F)]] = self.g_src
        self.backbone = [
            (f * Lf + Lf // 2, ((f + 1) % F) * Lf + Lf // 2) for f in range(F)
        ]  # closed ring through the feeder midpoints
        feeder = lambda n: n // Lf
        cand = set()
        while len(cand) < M:
            a, b = rng.integers(0, N, 2)
            if (
                feeder(a) != feeder(b)
                and (a, b) not in cand
                and (b, a) not in cand
                and (min(a, b), max(a, b)) not in [tuple(sorted(x)) for x in self.backbone]
            ):
                cand.add((int(min(a, b)), int(max(a, b))))
        self.ties = sorted(cand)
        self.M = M

    def edges(self, severed, closed_ties):
        E = [(a, b, self.g_line) for (a, b) in self.lines if (a, b) != severed]
        E += [(a, b, self.g_tie) for (a, b) in self.backbone] + [
            (a, b, self.g_tie) for (a, b) in closed_ties
        ]
        return E

    @staticmethod
    def lap(N, E):
        L = np.zeros((N, N))
        for a, b, w in E:
            L[a, a] += w
            L[b, b] += w
            L[a, b] -= w
            L[b, a] -= w
        return L

    def volts(self, E, gload):
        Mx = self.lap(self.N, E) + np.diag(self.src + gload)
        return np.linalg.solve(Mx + 1e-9 * np.eye(self.N), self.src * self.V0)

    def metric(self, V, Vpre):
        ok = V >= 0.9 * Vpre
        return float(ok.mean()), float(np.mean(np.clip(V / Vpre, 0, 1.2))), float(V.min())


def greedy_lambda2(tb, severed, gload, k):
    """Spectral selection: k greedy steps; each step eigendecomposes L once and scores every open tie by the rank-one secular root.
    Ties that join two components (remove a zero eigenvalue) are preferred, as in solver.cpp."""
    closed = []
    N = tb.N
    its = 0
    for _ in range(k):
        L = Testbed.lap(N, tb.edges(severed, closed))
        lam, U = eigh(L)
        best = None
        opens = [t for t in tb.ties if t not in closed]
        scores = []
        for p, q in opens:
            c = (U[p] - U[q]) ** 2
            l2, it = secular_lambda2(lam, c, tb.g_tie)
            its += it
            joins = float(c[lam < 1e-7].sum()) > 1e-6
            scores.append((joins, l2, (p, q)))
        anyj = any(s[0] for s in scores)
        cands = [s for s in scores if s[0] == anyj]
        pick = max(cands, key=lambda s: s[1])[2]
        closed.append(pick)
    return closed


def greedy_sm(tb, severed, gload, k, kind):
    """Sherman-Morrison greedy on the DC model (one inverse per step, O(N) per candidate).
    kind 'reff': minimise sum_i (L_g^{-1})_ii, effective resistance of every node to the source set (L_g = L + diag(src), pseudo-inverse regularised for source-less islands).
    kind 'volt': maximise the predicted recovered-node count then mean voltage, using V' = V - w Z a (a^T V)/(1 + w a^T Z a), Z = (L + diag(src+load))^{-1}.
    """
    N = tb.N
    closed = []
    for _ in range(k):
        E = tb.edges(severed, closed)
        Lm = Testbed.lap(N, E)
        if kind == "reff":
            Z = np.linalg.inv(Lm + np.diag(tb.src) + 1e-6 * np.eye(N))
            V = None
        else:
            Z = np.linalg.inv(Lm + np.diag(tb.src + gload) + 1e-9 * np.eye(N))
            V = Z @ (tb.src * tb.V0)
        best = None
        for p, q in [t for t in tb.ties if t not in closed]:
            za = Z[:, p] - Z[:, q]
            den = 1 + tb.g_tie * (za[p] - za[q])
            if kind == "reff":
                s = -float(np.sum(np.diag(Z) - tb.g_tie * za**2 / den))
            else:
                Vn = V - tb.g_tie * za * (V[p] - V[q]) / den
                s = (float(np.sum(Vn >= 0.9 * tb.Vpre)), float(Vn.sum()))
            if best is None or s > best[0]:
                best = (s, (p, q))
        closed.append(best[1])
    return closed


def testbed_suite(F, Lf, M, ks, n_scen, rng, with_corr=True):
    tb = Testbed(F, Lf, M, rng)
    N = tb.N
    names = [
        "none",
        "random",
        "spectral (greedy lambda_2)",
        "Sherman-Morrison R_eff",
        "Sherman-Morrison voltage",
        "oracle (exhaustive)",
        "all ties (unbudgeted)",
    ]
    out = {k: {n: dict(rec=[], vr=[], vmin=[], opt=[], regret=[]) for n in names} for k in ks}
    corr_rows = []
    tm = dict(secular=[], eigh=[], reff=[])
    for _ in range(n_scen):
        gload = 0.05 + 0.3 * rng.random(N)
        tb.Vpre = tb.volts(tb.edges(None, []), gload)
        while True:
            severed = tb.lines[rng.integers(len(tb.lines))]
            V0 = tb.volts(tb.edges(severed, []), gload)
            if (V0 >= 0.9 * tb.Vpre).mean() < 0.95:
                break  # the fault must actually cost something
        ev = lambda tl: tb.metric(tb.volts(tb.edges(severed, tl), gload), tb.Vpre)
        for k in ks:
            res = {}
            res["none"] = ev([])
            idx = rng.choice(M, k, replace=False)
            res["random"] = ev([tb.ties[i] for i in idx])
            res["spectral (greedy lambda_2)"] = ev(greedy_lambda2(tb, severed, gload, k))
            res["Sherman-Morrison R_eff"] = ev(greedy_sm(tb, severed, gload, k, "reff"))
            res["Sherman-Morrison voltage"] = ev(greedy_sm(tb, severed, gload, k, "volt"))
            best = max(
                (ev(list(c)) + (c,) for c in combinations(tb.ties, k)), key=lambda r: (r[0], r[1])
            )
            res["oracle (exhaustive)"] = best[:3]
            res["all ties (unbudgeted)"] = ev(list(tb.ties))
            for n, r in res.items():
                o = out[k][n]
                o["rec"].append(r[0])
                o["vr"].append(r[1])
                o["vmin"].append(r[2])
                o["opt"].append(r[0] >= best[0] - 1e-12)
                o["regret"].append(best[0] - r[0])
        if (
            with_corr and len(corr_rows) < 150
        ):  # every single candidate tie: score vs resulting voltage, within this scenario
            L = Testbed.lap(N, tb.edges(severed, []))
            lam, U = eigh(L)
            Z = np.linalg.inv(L + np.diag(tb.src) + 1e-6 * np.eye(N))
            l2s, rs, vm, vmin = [], [], [], []
            for p, q in tb.ties:
                l2s.append(secular_lambda2(lam, (U[p] - U[q]) ** 2, tb.g_tie)[0])
                za = Z[:, p] - Z[:, q]
                rs.append(
                    -float(np.sum(np.diag(Z) - tb.g_tie * za**2 / (1 + tb.g_tie * (za[p] - za[q]))))
                )
                r = ev([(p, q)])
                vm.append(r[1])
                vmin.append(r[2])
            corr_rows.append(dict(l2=l2s, reff=rs, vm=vm, vmin=vmin))
    # timing: scoring all M candidate ties of one scenario
    L = Testbed.lap(N, tb.edges(severed, []))
    lam, U = eigh(L)

    def t_(f, reps=5):
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts) * 1e6)

    tm["secular_us_all_candidates"] = t_(
        lambda: [secular_lambda2(lam, (U[p] - U[q]) ** 2, tb.g_tie) for p, q in tb.ties]
    )
    tm["eigh_us_per_candidate_set"] = t_(
        lambda: [
            eigh(
                L + tb.g_tie * np.outer(np.eye(N)[p] - np.eye(N)[q], np.eye(N)[p] - np.eye(N)[q]),
                eigvals_only=True,
            )
            for p, q in tb.ties
        ]
    )
    Zr = np.linalg.inv(L + np.diag(tb.src) + 1e-6 * np.eye(N))
    tm["sherman_morrison_reff_us_all_candidates"] = t_(
        lambda: [
            -np.sum(
                np.diag(Zr)
                - tb.g_tie
                * (Zr[:, p] - Zr[:, q]) ** 2
                / (1 + tb.g_tie * (Zr[p, p] + Zr[q, q] - 2 * Zr[p, q]))
            )
            for p, q in tb.ties
        ]
    )
    summ = {
        str(k): {
            n: dict(
                recovered_frac=float(np.mean(v["rec"])),
                mean_V_over_Vpre=float(np.mean(v["vr"])),
                min_V=float(np.mean(v["vmin"])),
                optimal_rate=float(np.mean(v["opt"])),
                mean_regret=float(np.mean(v["regret"])),
            )
            for n, v in out[k].items()
        }
        for k in ks
    }
    cs = {}
    if corr_rows:
        for sc in ("l2", "reff"):
            for tgt in ("vm", "vmin"):
                sp = [
                    spearmanr(r[sc], r[tgt])[0]
                    for r in corr_rows
                    if np.std(r[sc]) > 1e-12 and np.std(r[tgt]) > 1e-12
                ]
                allx = np.concatenate([r[sc] for r in corr_rows])
                ally = np.concatenate([r[tgt] for r in corr_rows])
                cs[f"{sc}_vs_{tgt}"] = dict(
                    spearman_within_scenario_mean=float(np.nanmean(sp)),
                    spearman_pooled=float(spearmanr(allx, ally)[0]),
                    pearson_pooled=float(np.corrcoef(allx, ally)[0, 1]),
                    n_scenarios=len(sp),
                )
    return dict(
        N=N,
        feeders=F,
        nodes_per_feeder=Lf,
        standby_ties=M,
        scenarios=n_scen,
        results=summ,
        ranking_correlation=cs,
        timing_us=tm,
        names=names,
    )


def fig_testbed(TB, path):
    names = TB[0]["names"]
    cols = ["#999999", "#868e96", C_D, C_B, C_A, "#111111", C_C]
    fig, axs = plt.subplots(1, len(TB) * 2, figsize=(14, 4.4), sharey=False)
    ai = 0
    for tb in TB:
        ks = sorted(int(k) for k in tb["results"])
        wd = 0.11
        for key, ttl in (
            ("recovered_frac", "recovered nodes (V >= 90 % of pre-fault)"),
            ("optimal_rate", "scenarios where the budget-k set is optimal"),
        ):
            ax = axs[ai]
            ai += 1
            for j, n in enumerate(names):
                if key == "optimal_rate" and n in ("none", "all ties (unbudgeted)"):
                    continue
                ax.bar(
                    np.arange(len(ks)) + (j - 3) * wd,
                    [tb["results"][str(k)][n][key] for k in ks],
                    wd,
                    color=cols[j],
                    label=n,
                )
            ax.set_xticks(range(len(ks)))
            ax.set_xticklabels([f"k = {k}" for k in ks])
            ax.set_title(f"N = {tb['N']}: {ttl}", fontsize=8.8)
            ax.set_ylim(0, 1.05)
    axs[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle(
        "Scaled testbed: single line fault, k of M standby ties may be closed (exact DC steady state; random loads and faults)",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, path)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ntr = 100 if args.quick else 1000
    rng = np.random.default_rng(20261127)
    P = lambda f: os.path.join(args.out, f)
    R = dict(
        title="Spectral Tie-Line Selection",
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            matplotlib=matplotlib.__version__,
            cpu=(
                subprocess.run(
                    "lscpu | grep -m1 'Model name'", shell=True, capture_output=True, text=True
                )
                .stdout.split(":")[-1]
                .strip()
            ),
            platform=platform.platform(),
            seed=20261127,
        ),
    )
    print("[1/8] accuracy suites (connected baselines) ...")
    acc = {}
    res_fig = {}
    for lab, gen in (("N=6", microgrid6), ("N=50", microgrid50)):
        n, edges, w, pairs = gen(rng)
        ind = accuracy_suite(n, edges, w, pairs, rng, ntr, sequential=False)
        seq = accuracy_suite(n, edges, w, pairs, rng, ntr, sequential=True)
        acc[lab] = dict(independent=summarise(ind, n), sequential=summarise(seq, n))
        res_fig[lab] = ind
        print(
            f"   {lab}: independent max rel err {acc[lab]['independent']['max_rel_err']:.2e}, iters mean {acc[lab]['independent']['iters_mean']:.2f} max {acc[lab]['independent']['iters_max']}; sequential max rel err {acc[lab]['sequential']['max_rel_err']:.2e}"
        )
    R["accuracy"] = acc
    print("[2/8] scaling benchmark ...")
    sizes = (
        [6, 10, 20, 50, 100]
        if args.quick
        else [6, 10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 500]
    )
    R["scaling"] = scaling_suite(sizes, rng)
    for r in R["scaling"]:
        print(
            f"   N={r['n']:4d}  eigh {r['t_eigh_us']:9.1f} us | all-roots {r['t_allroots_us']:9.1f} us | secular {r['t_secular_us']:7.1f} us  (iters {r['iters']}, err {r['err_lambda2']:.1e})"
        )
    print("[3/8] building solver.cpp, benchmarks, disconnected-baseline suite ...")
    tmp = tempfile.mkdtemp()
    exe = build_cpp(tmp)
    exe_d = os.path.join(tmp, "solver_d")
    subprocess.run(
        [
            "g++",
            "-O2",
            "-std=c++17",
            "-DCTRL_DOUBLE",
            "-o",
            exe_d,
            os.path.join(HERE, "solver.cpp"),
        ],
        check=True,
    )
    R["cpp_bench_float32"] = json.loads(
        subprocess.run([exe, "bench"], capture_output=True, text=True, check=True).stdout
    )
    R["cpp_bench_float64"] = json.loads(
        subprocess.run([exe_d, "bench"], capture_output=True, text=True, check=True).stdout
    )
    dsum, dout, dref, dkinds = disconnected_suite(exe, exe_d, rng)
    R["disconnected_baseline"] = dsum
    print(
        f"   disconnected: float32 max abs err {dsum['float32']['max_abs_err']:.2e}, float64 {dsum['float64']['max_abs_err']:.2e}; iters mean {dsum['float32']['iters_mean']:.2f} max {dsum['float32']['iters_max']}"
    )
    fig_disconnected(dout, dref, dkinds, P("photo4b_disconnected_baseline.png"))
    print("[4/8] fault transients (C++ ODE, autonomous detection) ...")
    R["transient"] = {}
    for tag, rl, isg in (
        ("spec_R1.0ohm", 1.0, 12 / 1.8),
        ("variant_R0.1ohm_pump6.67A", 0.1, 12 / 1.8),
        ("variant_R0.1ohm_pump4A", 0.1, 4.0),
    ):
        base = run_transient(exe, mode=0, rline=rl, noise=1, isurge=isg)
        sp = run_transient(exe, mode=1, rline=rl, noise=1, isurge=isg)
        mb, ms = transient_metrics(base), transient_metrics(sp)
        R["transient"][tag] = dict(
            rline_ohm=rl, pump_locked_rotor_A=isg, baseline_breaker=mb, spectral=ms
        )
        print(
            f"   {tag}: breaker V6 final {mb['V6']['final_V']:.2f} (min {mb['V6']['min_V']:.2f}) | spectral V6 min {ms['V6']['min_V']:.2f} final {ms['V6']['final_V']:.2f}, V5 final {ms['V5']['final_V']:.2f}, detect +{ms['detect_ms']} ms, false detections {ms['false_detections_before_event']}, ties {[(c['tie'], round(c['t_ms'], 1)) for c in ms['tie_closures']]}"
        )
        sub = (
            "Fault recovery, spec line resistance ($R_{ij}=1.0\\ \\Omega$), $I_{lr}=6.67$ A"
            if rl == 1.0
            else rf"Fault recovery, variant $R_{{ij}}=0.1\ \Omega$, pump $I_{{lr}}={isg:.2f}$ A"
            + (" (e46 overloaded before the fault)" if isg > 5 else "")
        )
        sub += "  -  autonomous fault detection; C++ ODE plant with sensor noise"
        fn = {
            "spec_R1.0ohm": "photo5_fault_recovery.png",
            "variant_R0.1ohm_pump6.67A": "photo5b_fault_recovery_R0p1ohm_6p67A.png",
            "variant_R0.1ohm_pump4A": "photo5c_fault_recovery_R0p1ohm_4A.png",
        }[tag]
        fig_transient(base, sp, mb, ms, P(fn), sub)
        for nm, T in (("baseline", base), ("spectral", sp)):
            np.savetxt(
                P(f"transient_{tag}_{nm}.csv"),
                np.column_stack([T[k] for k in T]),
                delimiter=",",
                header=",".join(T),
                comments="",
            )
    print("[5/8] engineering log studies (soft start, diode, backward Euler, RK4) ...")
    study, Tss, nodi, di = softstart_study(exe)
    R["softstart_study"] = study
    fig_softstart(Tss, nodi, di, study, P("photo8_softstart_inrush.png"))
    print(
        f"   inrush peak: instant {study['0']['peak_tie_A']:.1f} A -> 1 ms ramp {study['1.0']['peak_tie_A']:.1f} A; kickback min {study['diode']['V6_min_without']:.2f} V -> {study['diode']['V6_min_with']:.2f} V"
    )
    rk = [rk4_demo(1.0), rk4_demo(0.1)]
    R["rk4_stiffness"] = [
        dict(
            rline=r,
            h_lambda_max=float(rho),
            diverged=bool((not np.all(np.isfinite(V))) or np.abs(V).max() > 1e6),
        )
        for r, (t, V, rho) in zip((1.0, 0.1), rk)
    ]
    bec = be_convergence(exe)
    R["backward_euler_convergence"] = bec
    fig_iterlog(R["cpp_bench_float32"], rk, bec, P("photo9_iterations_log.png"))
    print("[6/8] Monte Carlo fault sweep ...")
    nl = 20 if args.quick else 200
    d = run_sweep(exe, nl)
    d.to_csv(P("fault_sweep_raw.csv"), index=False)
    d, tab = sweep_tables(d)
    R["fault_sweep"] = dict(
        loads_per_fault=nl,
        load_range_A=[2.0, 10.0],
        runs=int(len(d)),
        budget_note="controllers 1-4 may close exactly one tie; 5 and 6 are unbudgeted references",
        table=tab,
    )
    R["detection_consistency"] = detection_consistency(d)
    print("   detection:", R["detection_consistency"])
    cor = lambda2_correlation(d)
    R["lambda2_vs_voltage"] = cor
    for k in ("spectral_1_tie", "all_closing_controllers"):
        p = cor[k]["pooled"]
        print(f"   {k}: pooled V5 {p['V5']}; V6 {p['V6']}")
    fig_lambda2_voltage(d, cor, P("photo6_lambda2_vs_voltage.png"))
    fig_controllers(tab, P("photo7_controller_baselines.png"))
    import pandas as pd

    pd.DataFrame(tab).to_csv(P("fault_sweep_table.csv"), index=False)
    print("[7/8] scaled testbed (N = 24, 30; k of M ties) ...")
    ns = 30 if args.quick else 300
    TB = [
        testbed_suite(4, 6, 20, (1, 2, 3), ns, np.random.default_rng(777)),
        testbed_suite(5, 6, 24, (1, 2, 3), ns, np.random.default_rng(778)),
    ]
    R["scaled_testbed"] = TB
    fig_testbed(TB, P("photo10_scaled_testbed.png"))
    for t in TB:
        print(
            f"   N={t['N']}: "
            + "; ".join(
                f"k={k}: "
                + ", ".join(
                    f"{n.split(' ')[0]}={v['recovered_frac']:.2f}"
                    for n, v in t["results"][k].items()
                )
                for k in ("1", "2")
            ),
            t["ranking_correlation"],
        )
    print("[8/8] figures ...")
    fig_architecture(P("photo2_architecture.png"))
    fig_scaling(
        R["scaling"],
        P("photo3_runtime_scaling.png"),
        f"Measured with numpy/scipy ({R['environment']['python']}) on: {R['environment']['cpu']}; interpreted-Python overhead dominates at small $N$.",
    )
    fig_accuracy(res_fig, P("photo4_accuracy_convergence.png"))
    with open(P("results.json"), "w") as f:
        json.dump(R, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    shutil.rmtree(tmp, ignore_errors=True)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
