// solver.cpp - spectral tie-line selection for a 6-node DC microgrid.
// Rank-one secular lambda_2 solver, backward-Euler plant, controllers, benchmarks.
// No dependencies.
//
// build:  g++ -O2 -std=c++17 -o solver solver.cpp
//         add -DCTRL_DOUBLE to run the controller in double instead of float
//
// commands:
//   ./solver bench                  accuracy/iteration/latency benchmark (JSON)
//   ./solver secbatch < cases.txt   lambda_2 for Laplacians read from stdin
//   ./solver transient [options]    100 ms fault transient, CSV on stdout
//   ./solver sweep [options]        every single-edge fault x random pump loads x controllers
//
// transient / sweep options (default in brackets):
//   --mode 0..5      0 thermal breaker, 1 spectral, 2 random tie, 3 close all,
//                    4 brute force (40 ms V5+V6), 5 oracle (80 ms)       [1]
//   --budget K       max ties a controller may close                     [unlimited]
//   --scen 0|1|2     0 pump starts at t_f, 1 pump already running when
//                    the line faults, 2 pump starts at t_f, fault 5 ms later [1]
//   --fault 0..3     which line fails: e13 e24 e35 e46                   [1]
//   --rline R        line resistance, ohm                                [1.0]
//   --isurge A       pump locked-rotor current (6.6667 A is 1.8 ohm)      [6.6667]
//   --ramp MS        tie soft-start ramp, 0 = instant                    [1.0]
//   --diode 0|1      freewheel diode across the pump inductor            [1]
//   --didt A_PER_MS  fault detector di/dt threshold                      [1.0]
//   --crit X         lambda_2 threshold                                  [0.50]
//   --noise 0|1      current sensor noise, sigma = 8 mA                  [1]
//   --nsub N         backward-Euler sub-steps per 0.1 ms step            [5]
//   --n N --seed S   sweep only: loads per fault, RNG seed
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef CTRL_DOUBLE
typedef double real;
#else
typedef float real;
#endif

static const int NMAX = 6;

// ================================================================ cyclic Jacobi eigensolver (n <= 6)
// Convergence: sum of squared off-diagonals <= tol * ||A||_F^2 (relative; an absolute threshold exits
// prematurely on small-weight matrices and never fires on large ones -- see the sweep audit in `bench`).
// g_jacobi_sweeps logs the count.
static int g_jacobi_sweeps = 0;
static bool g_jacobi_abs_legacy =
    false; // bench only: the original absolute 1e-14 (float) / 1e-26 (double) exit test
template <typename T> static void eig_sym(int n, T A[NMAX][NMAX], T lam[NMAX], T U[NMAX][NMAX]) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            U[i][j] = (i == j) ? T(1) : T(0);
    T frob2 = 0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            frob2 += A[i][j] * A[i][j];
    const T rel = T(sizeof(T) == 4 ? 1e-13 : 1e-30);
    int sweep = 0;
    for (; sweep < 30; sweep++) {
        T off = 0;
        for (int p = 0; p < n; p++)
            for (int q = p + 1; q < n; q++)
                off += A[p][q] * A[p][q];
        if (g_jacobi_abs_legacy ? (off < T(sizeof(T) == 4 ? 1e-14 : 1e-26)) : (off <= rel * frob2))
            break;
        for (int p = 0; p < n - 1; p++)
            for (int q = p + 1; q < n; q++) {
                if (std::fabs(A[p][q]) < T(1e-30))
                    continue;
                T theta = (A[q][q] - A[p][p]) / (T(2) * A[p][q]);
                T t = (theta >= 0 ? T(1) : T(-1)) / (std::fabs(theta) + std::sqrt(theta * theta + T(1)));
                T c = T(1) / std::sqrt(t * t + T(1)), s = t * c;
                for (int k = 0; k < n; k++) {
                    T akp = A[k][p], akq = A[k][q];
                    A[k][p] = c * akp - s * akq;
                    A[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < n; k++) {
                    T apk = A[p][k], aqk = A[q][k];
                    A[p][k] = c * apk - s * aqk;
                    A[q][k] = s * apk + c * aqk;
                }
                for (int k = 0; k < n; k++) {
                    T ukp = U[k][p], ukq = U[k][q];
                    U[k][p] = c * ukp - s * ukq;
                    U[k][q] = s * ukp + c * ukq;
                }
            }
    }
    g_jacobi_sweeps = sweep;
    int idx[NMAX];
    for (int i = 0; i < n; i++)
        idx[i] = i;
    std::sort(idx, idx + n, [&](int a, int b) { return A[a][a] < A[b][b]; });
    T Us[NMAX][NMAX];
    for (int k = 0; k < n; k++) {
        lam[k] = A[idx[k]][idx[k]];
        for (int i = 0; i < n; i++)
            Us[i][k] = U[i][idx[k]];
    }
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++)
            U[i][k] = Us[i][k];
}

// ================================================================ rank-one secular solver (v3)
// New second-smallest eigenvalue of  L + dw a a^T,  given eigenpairs of L (lam ascending) and c[k] = (u_k^T
// a)^2. Roots of f(x) = 1 + dw sum_k c_k/(lam_k - x) (Bunch-Nielsen-Sorensen 1978) are found by safeguarded
// Newton on the pole-scaled function g = [A][B] f (A = x - p_a, B = p_b - x for the bracketing poles); Newton
// convergence is tested BEFORE the bracket update.  Valid for a disconnected L as well: the sum runs over all
// k with c_k > 0, eigenvalues with c_k ~ 0 are deflated, near-degenerate poles are merged, lambda_2,new = 2nd
// smallest of {deflated} U {root_1, root_2}.
template <typename T>
static T secular_lambda2(int n, const T lam[NMAX], const T c[NMAX], T dw, int &iters, T tol = T(1e-6),
                         int maxit = 12) {
    iters = 0;
    if (sizeof(T) == 4)
        tol = std::max(
            tol, T(6e-7) * (T(1) + lam[n - 1])); // float32 cannot resolve an absolute 1e-6 once lambda >~ 4
    const T ctol = T(sizeof(T) == 4 ? 1e-9 : 1e-14);
    T d[NMAX];
    int nd = 0;
    T p[NMAX], pc[NMAX];
    int r = 0;
    T csum = 0;
    const T tolc = T(sizeof(T) == 4 ? 1e-5 : 1e-10) * (T(1) + lam[n - 1]);
    for (int k = 0; k < n; k++) {
        if (c[k] > ctol) {
            csum += c[k];
            if (r > 0 && lam[k] - p[r - 1] <= tolc) {
                p[r - 1] = (p[r - 1] * pc[r - 1] + lam[k] * c[k]) / (pc[r - 1] + c[k]);
                pc[r - 1] += c[k];
                d[nd++] = p[r - 1];
            } else {
                p[r] = lam[k];
                pc[r] = c[k];
                r++;
            }
        } else
            d[nd++] = lam[k];
    }
    for (int i = 1; i < nd; i++) {
        T v = d[i];
        int j = i - 1;
        while (j >= 0 && d[j] > v) {
            d[j + 1] = d[j];
            j--;
        }
        d[j + 1] = v;
    }
    if (r == 0 || dw == T(0))
        return n >= 2 ? (nd >= 2 ? d[1] : lam[1]) : T(0);
    auto root = [&](int j) -> T {
        T lo, hi;
        int ia, ib;
        if (dw > 0) {
            ia = j;
            ib = (j + 1 < r) ? j + 1 : -1;
            lo = p[j];
            hi = (ib >= 0) ? p[ib] : p[r - 1] + dw * csum;
        } else {
            ia = (j > 0) ? j - 1 : -1;
            ib = j;
            lo = (ia >= 0) ? p[ia] : T(0);
            hi = p[j];
        }
        if (hi - lo <= tol)
            return T(0.5) * (lo + hi);
        auto g = [&](T x, T &gp) {
            T A = (ia >= 0) ? x - p[ia] : T(1), B = (ib >= 0) ? p[ib] - x : T(1);
            T so = 0, so2 = 0;
            for (int k = 0; k < r; k++) {
                if (k == ia || k == ib)
                    continue;
                T dd = p[k] - x;
                so += pc[k] / dd;
                so2 += pc[k] / (dd * dd);
            }
            T h = T(1) + dw * so;
            T val = A * B * h;
            T dA = (ia >= 0) ? T(1) : T(0), dB = (ib >= 0) ? T(-1) : T(0);
            T der = (dA * B + A * dB) * h + A * B * dw * so2;
            if (ia >= 0) {
                val += -dw * pc[ia] * B;
                der += dw * pc[ia] * (-dB);
            }
            if (ib >= 0) {
                val += dw * pc[ib] * A;
                der += dw * pc[ib] * dA;
            }
            gp = der;
            return val;
        };
        T x = p[j] + dw * pc[j]; // Fiedler-projection (first-order) initial guess
        if (!(x > lo && x < hi))
            x = T(0.5) * (lo + hi);
        for (int it = 0; it < maxit; it++) {
            T gp, gx = g(x, gp);
            iters++;
            T ns = (gp != T(0)) ? gx / gp : T(0);
            if (gp != T(0) && std::fabs(ns) <= tol && x - ns > lo && x - ns < hi) {
                x -= ns;
                break;
            } // converged
            if ((dw > 0) == (gx > 0))
                hi = x;
            else
                lo = x;
            T xn = (gp != T(0)) ? x - ns : T(0.5) * (lo + hi);
            if (!(xn > lo && xn < hi))
                xn = T(0.5) * (lo + hi); // safeguard -> bisection
            x = xn;
            if (hi - lo <= tol)
                break;
        }
        return x;
    };
    T r1 = root(0);
    T best[3];
    int nb = 0;
    for (int i = 0; i < nd && i < 2; i++)
        best[nb++] = d[i];
    best[nb++] = r1;
    std::sort(best, best + nb);
    T cand = (nb >= 2) ? best[1] : T(0);
    if (((nd == 0) || (r1 <= d[0])) && r >= 2) {
        T r2 = root(1);
        T all[4];
        int m = 0;
        for (int i = 0; i < nd && i < 2; i++)
            all[m++] = d[i];
        all[m++] = r1;
        all[m++] = r2;
        std::sort(all, all + m);
        cand = all[1];
    }
    return cand;
}

// v1, kept only so `bench` can reproduce the original failure: plain Newton on f(x) itself, convergence
// tested AFTER the bracket update (once the bracket collapses onto a root that rounding noise has put on the
// wrong side, the step is rejected and bisection throws the iterate away).  No pole merging.
template <typename T>
static T secular_lambda2_v1(int n, const T lam[NMAX], const T c[NMAX], T dw, int &iters, T tol = T(1e-6),
                            int maxit = 12) {
    iters = 0;
    const T ctol = T(sizeof(T) == 4 ? 1e-9 : 1e-14);
    T d[NMAX];
    int nd = 0;
    T p[NMAX], pc[NMAX];
    int r = 0;
    T csum = 0;
    for (int k = 0; k < n; k++) {
        if (c[k] > ctol) {
            p[r] = lam[k];
            pc[r] = c[k];
            r++;
            csum += c[k];
        } else
            d[nd++] = lam[k];
    }
    if (r == 0 || dw == T(0))
        return n >= 2 ? (nd >= 2 ? d[1] : lam[1]) : T(0);
    auto f = [&](T x, T &fp) {
        T s = 0;
        fp = 0;
        for (int j = 0; j < r; j++) {
            T dd = p[j] - x;
            s += pc[j] / dd;
            fp += pc[j] / (dd * dd);
        }
        fp *= dw;
        return T(1) + dw * s;
    };
    auto root = [&](int j) -> T {
        T lo, hi;
        if (dw > 0) {
            lo = p[j];
            hi = (j + 1 < r) ? p[j + 1] : p[r - 1] + dw * csum;
        } else {
            lo = (j > 0) ? p[j - 1] : T(0);
            hi = p[j];
        }
        if (hi - lo <= tol)
            return T(0.5) * (lo + hi);
        T x = p[j] + dw * pc[j];
        if (!(x > lo && x < hi))
            x = T(0.5) * (lo + hi);
        for (int it = 0; it < maxit; it++) {
            T fp, fx = f(x, fp);
            iters++;
            if ((dw > 0) == (fx > 0))
                hi = x;
            else
                lo = x;
            T xn = x - fx / fp;
            if (!(xn > lo && xn < hi))
                xn = T(0.5) * (lo + hi);
            T step = std::fabs(xn - x);
            x = xn;
            if (step <= tol || hi - lo <= tol)
                break;
        }
        return x;
    };
    T r1 = root(0);
    T best[3];
    int nb = 0;
    for (int i = 0; i < nd && i < 2; i++)
        best[nb++] = d[i];
    best[nb++] = r1;
    std::sort(best, best + nb);
    T cand = (nb >= 2) ? best[1] : T(0);
    if (((nd == 0) || (r1 <= d[0])) && r >= 2) {
        T r2 = root(1);
        T all[4];
        int m = 0;
        for (int i = 0; i < nd && i < 2; i++)
            all[m++] = d[i];
        all[m++] = r1;
        all[m++] = r2;
        std::sort(all, all + m);
        cand = all[1];
    }
    return cand;
}

// ================================================================ microgrid model
static const double VNOM = 12.0, RSRC = 0.15, CBUS = 1000e-6, RL5 = 6.0, LPUMP = 15e-3;
static const double IMAX = 4.5, WTIE = 12.0, DT = 1e-4, TTHERM = 15e-3;
static const double VF = 0.7, GD = 50.0;        // freewheel diode: forward drop [V], on-conductance [S]
static const int EA[7] = {0, 1, 2, 3, 0, 2, 2}; // e13 e24 e35 e46 T14 T34 T36 (0-based nodes)
static const int EB[7] = {2, 3, 4, 5, 3, 3, 5};

struct Params {
    double rline = 1.0, isurge = 12.0 / 1.8, crit = 0.5, release_gap = 0.15, tend = 100.0, ramp_ms = 1.0,
           didt = 1.0, tfault = 20.0;
    int mode = 1, scen = 1, fault = 1, nsub = 5, n = 50, budget = 99;
    bool noise = true, diode = true;
    uint32_t seed = 12345;
};
struct Plant {
    double V[6], Ip = 0, time = 0, therm[4] = {0, 0, 0, 0}, tclose[7] = {0, 0, 0, 0, 0, 0, 0};
    bool closed[7] = {true, true, true, true, false, false, false};
    bool pumpOn = false;
};
struct Rng { // mulberry32 + Box-Muller, identical in engine.js
    uint32_t s;
    bool has = false;
    double spare = 0;
    explicit Rng(uint32_t seed) : s(seed) {
    }
    double u() {
        s += 0x6D2B79F5u;
        uint32_t t = s;
        t = (t ^ (t >> 15)) * (t | 1u);
        t ^= t + (t ^ (t >> 7)) * (t | 61u);
        return double((t ^ (t >> 14))) / 4294967296.0;
    }
    double gauss() {
        if (has) {
            has = false;
            return spare;
        }
        double u1 = u(), u2 = u();
        if (u1 < 1e-12)
            u1 = 1e-12;
        double m = std::sqrt(-2.0 * std::log(u1));
        spare = m * std::sin(6.283185307179586 * u2);
        has = true;
        return m * std::cos(6.283185307179586 * u2);
    }
};

// conductance of edge e at time t [S]: lines 1/R, ties WTIE; a closing tie ramps 0 -> WTIE over ramp_ms (soft
// start)
static double gedge(const Plant &P, const Params &pr, int e, double t) {
    if (!P.closed[e])
        return 0.0;
    double g = (e < 4) ? 1.0 / pr.rline : WTIE;
    if (e >= 4 && pr.ramp_ms > 0) {
        double f = (t - P.tclose[e]) / (pr.ramp_ms * 1e-3);
        g *= (f < 0 ? 0 : (f > 1 ? 1 : f));
    }
    return g;
}
static void branch_currents(const Plant &P, const Params &pr, double I[7]) {
    for (int e = 0; e < 7; e++)
        I[e] = gedge(P, pr, e, P.time) * (P.V[EA[e]] - P.V[EB[e]]);
}
static void solve6(double A[6][7], double x[6]) { // Gauss-Jordan, partial pivoting
    for (int c = 0; c < 6; c++) {
        int p = c;
        for (int r = c + 1; r < 6; r++)
            if (std::fabs(A[r][c]) > std::fabs(A[p][c]))
                p = r;
        if (p != c)
            for (int k = c; k < 7; k++)
                std::swap(A[c][k], A[p][k]);
        double dv = A[c][c];
        for (int k = c; k < 7; k++)
            A[c][k] /= dv;
        for (int r = 0; r < 6; r++)
            if (r != c) {
                double fct = A[r][c];
                if (fct != 0)
                    for (int k = c; k < 7; k++)
                        A[r][k] -= fct * A[c][k];
            }
    }
    for (int i = 0; i < 6; i++)
        x[i] = A[i][6];
}
// One backward-Euler step (L-stable: no step-size limit from the 12 S ties / 10 S lines).  The pump inductor
// is eliminated analytically (Ip_new = beta V6_new + a Ip_old); the freewheel diode is a two-state element
// resolved by an active-set pass.
static void be_step(Plant &P, const Params &pr, double h) {
    double te = P.time + h, g[7];
    for (int e = 0; e < 7; e++)
        g[e] = gedge(P, pr, e, te);
    const double rp = VNOM / pr.isurge, Lh = LPUMP / h, beta = 1.0 / (Lh + rp), a = Lh * beta;
    for (int pass = 0; pass < 2; pass++) {
        const bool diodeOn = (pass == 1);
        double A[6][7] = {};
        for (int i = 0; i < 6; i++) {
            A[i][i] += CBUS / h;
            A[i][6] += CBUS / h * P.V[i];
        }
        for (int i = 0; i < 2; i++) {
            A[i][i] += 1.0 / RSRC;
            A[i][6] += VNOM / RSRC;
        }
        A[4][4] += 1.0 / RL5;
        for (int e = 0; e < 7; e++)
            if (g[e] > 0) {
                int i = EA[e], j = EB[e];
                A[i][i] += g[e];
                A[j][j] += g[e];
                A[i][j] -= g[e];
                A[j][i] -= g[e];
            }
        if (P.pumpOn) {
            A[5][5] += beta;
            A[5][6] -= a * P.Ip;
        }
        if (diodeOn) {
            A[5][5] += GD;
            A[5][6] -= GD * VF;
        } // diode anode on ground, cathode on N6: injects -GD (V6 + VF)
        double x[6];
        solve6(A, x);
        if (!pr.diode || diodeOn || x[5] >= -VF) {
            for (int i = 0; i < 6; i++)
                P.V[i] = x[i];
            if (P.pumpOn)
                P.Ip = beta * x[5] + a * P.Ip;
            break;
        }
    }
    P.time = te;
}
static void thermal_breaker(Plant &P,
                            const Params &pr) { // legacy protection, present in every mode (true current)
    double I[7];
    branch_currents(P, pr, I);
    for (int e = 0; e < 4; e++) {
        if (!P.closed[e])
            continue;
        if (std::fabs(I[e]) > IMAX) {
            P.therm[e] += DT;
            if (P.therm[e] >= TTHERM)
                P.closed[e] = false;
        } else
            P.therm[e] = 0;
    }
}
static void plant_step(Plant &P, const Params &pr) {
    for (int i = 0; i < pr.nsub; i++)
        be_step(P, pr, DT / pr.nsub);
    thermal_breaker(P, pr);
}

// ================================================================ controller (1 kHz tick)
struct Ctrl {
    bool latched = false, acted = false, havePrev = false, detect = false;
    real lam2 = 0;
    int nIter = 0, fired = -1, hn = 0;
    double prevIm[7] = {0, 0, 0, 0, 0, 0, 0}, tFirst = -1, vh5[50], vh6[50];
    real hist[50];
    int nClosed = 0, nFalse = 0, vn = 0;
};
struct Graph {
    int n, map[6];
    real lam[NMAX], U[NMAX][NMAX];
};

// Nodes in the Laplacian: every node that has a closed edge or could be reached by a standby tie.  A node
// with neither (N2 after e24 opens, N5 after e35 opens) is physically islanded and cannot be helped by any
// tie, so it is left out; without that exclusion lambda_2 would stay 0 forever.  Weights of a clamped
// (overloaded) closed line stay in as w = 0.
static void build_graph(const Params &pr, const bool closed[7], const double Im[7], Graph &G) {
    bool act[6] = {false, false, false, false, false, false};
    for (int e = 0; e < 7; e++)
        if (closed[e])
            act[EA[e]] = act[EB[e]] = true; // nodes with a closed incident edge
    for (int e = 4; e < 7; e++)
        if (!closed[e])
            act[EA[e]] = act[EB[e]] = true; // nodes a standby tie can reach
    int n = 0;
    for (int i = 0; i < 6; i++)
        G.map[i] = act[i] ? n++ : -1;
    G.n = n;
    real L[NMAX][NMAX] = {};
    for (int e = 0; e < 7; e++) {
        if (!closed[e])
            continue;
        real w;
        if (e < 4) {
            real x = real(Im[e] / IMAX);
            real h = real(1) - x * x;
            w = real(VNOM / pr.rline) * (h > 0 ? h : real(0));
        } else
            w = real(WTIE);
        int i = G.map[EA[e]], j = G.map[EB[e]];
        L[i][i] += w;
        L[j][j] += w;
        L[i][j] -= w;
        L[j][i] -= w;
    }
    eig_sym<real>(n, L, G.lam, G.U);
}

// Selector: among open ties, prefer those that join two components (they remove a zero eigenvalue of L), then
// the largest rank-one lambda_2,new; candidates within 1 % of the best lambda_2,new are tied and resolved by
// list order T14, T34, T36.
static int select_tie(const Graph &G, const bool closed[7], real lam2, int &nIter) {
    real l2n[3];
    bool ok[3] = {false, false, false}, joins[3] = {false, false, false};
    const real tolz = real(sizeof(real) == 4 ? 2e-4 : 1e-7);
    nIter = 0;
    for (int t = 0; t < 3; t++) {
        int e = 4 + t;
        if (closed[e])
            continue;
        int p = G.map[EA[e]], q = G.map[EB[e]];
        if (p < 0 || q < 0)
            continue;
        real c[NMAX], cnull = 0;
        for (int k = 0; k < G.n; k++) {
            real x = G.U[p][k] - G.U[q][k];
            c[k] = x * x;
            if (G.lam[k] < tolz)
                cnull += c[k];
        }
        int it;
        l2n[t] = secular_lambda2<real>(G.n, G.lam, c, real(WTIE), it);
        nIter += it;
        joins[t] = cnull > real(1e-6);
        ok[t] = true;
    }
    bool anyJoin = false;
    for (int t = 0; t < 3; t++)
        if (ok[t] && joins[t])
            anyJoin = true;
    real best = -1;
    for (int t = 0; t < 3; t++)
        if (ok[t] && joins[t] == anyJoin && l2n[t] > best)
            best = l2n[t];
    if (!anyJoin && best - lam2 <= real(1e-6))
        return -1;
    for (int t = 0; t < 3; t++)
        if (ok[t] && joins[t] == anyJoin && l2n[t] >= real(0.99) * best)
            return 4 + t;
    return -1;
}

struct World {
    Plant P;
    Params pr;
    Ctrl C;
    Rng rng, rng2;
    long step = 0;
    World(const Params &p) : pr(p), rng(p.seed), rng2(p.seed ^ 0x9E3779B9u) {
    }
};

static void apply_events(World &W) {
    const double t = W.step * 0.1, tf = W.pr.tfault;
    if (W.pr.scen == 0 && std::fabs(t - tf) < 1e-9)
        W.P.pumpOn = true;
    if (W.pr.scen == 2) {
        if (std::fabs(t - tf) < 1e-9)
            W.P.pumpOn = true;
        if (std::fabs(t - (tf + 5.0)) < 1e-9)
            W.P.closed[W.pr.fault] = false;
    }
    if (W.pr.scen == 1 && std::fabs(t - tf) < 1e-9)
        W.P.closed[W.pr.fault] = false;
}
static void settle(World &W) {
    for (int i = 0; i < 6; i++)
        W.P.V[i] = 0;
    W.P.pumpOn = (W.pr.scen == 1);
    W.P.time = 0;
    for (int i = 0; i < 2000; i++)
        for (int k = 0; k < W.pr.nsub; k++)
            be_step(W.P, W.pr, DT / W.pr.nsub);
    for (int e = 0; e < 4; e++)
        W.P.therm[e] = 0;
    W.P.time = 0;
}
// Mode 4, "brute-force ODE (40 ms V5+V6)": forward-simulate 40 ms with that tie closed, J = mean(V5 + V6)
// over the last 2 ms. NOT the recovery metric and not a steady state, so it is a heuristic baseline, not an
// upper bound.
static double brute_score(const World &W, int tie) {
    Plant Q = W.P;
    Q.closed[tie] = true;
    Q.tclose[tie] = Q.time;
    double acc = 0;
    int cnt = 0;
    for (int s = 0; s < 400; s++) {
        plant_step(Q, W.pr);
        if (s >= 380) {
            acc += Q.V[4] + Q.V[5];
            cnt++;
        }
    }
    return acc / cnt;
}

// Mode 5, "oracle (recovery metric)": forward-simulate 80 ms with that tie closed and score the reported
// recovery margin J = min(V5/(0.9 V5_pre), V6/(0.8 V6_pre)), final voltages = mean of the last 5 ms;
// pre-fault voltages = max of the last 50 ticks.
static double oracle_score(const World &W, int tie, double v5pre, double v6pre) {
    Plant Q = W.P;
    Q.closed[tie] = true;
    Q.tclose[tie] = Q.time;
    double a5 = 0, a6 = 0;
    int cnt = 0;
    for (int s = 0; s < 800; s++) {
        plant_step(Q, W.pr);
        if (s >= 750) {
            a5 += Q.V[4];
            a6 += Q.V[5];
            cnt++;
        }
    }
    double m5 = v5pre > 0.5 ? (a5 / cnt) / (0.9 * v5pre) : 1e3,
           m6 = v6pre > 0.5 ? (a6 / cnt) / (0.8 * v6pre) : 1e3;
    return std::min(m5, m6) + 1e-6 * (a5 + a6) / cnt; // tiny tie-break toward higher voltage
}

static void control_tick(World &W, double &latUs) {
    const Params &pr = W.pr;
    Plant &P = W.P;
    Ctrl &C = W.C;
    double I[7], Im[7];
    branch_currents(P, pr, I);
    for (int e = 0; e < 7; e++)
        Im[e] = I[e] + (pr.noise ? 0.008 * W.rng.gauss() : 0.0);
    bool closedNow[7];
    for (int e = 0; e < 7; e++)
        closedNow[e] = P.closed[e];
    auto t0 = std::chrono::steady_clock::now();
    Graph G;
    build_graph(pr, closedNow, Im, G);
    C.lam2 = (G.n >= 2) ? G.lam[1] : real(0);
    C.fired = -1;
    C.nIter = 0;
    C.detect = false;
    const double tms = W.step * 0.1;
    if (C.vn == 50) {
        for (int i = 0; i < 49; i++) {
            C.vh5[i] = C.vh5[i + 1];
            C.vh6[i] = C.vh6[i + 1];
        }
        C.vn = 49;
    }
    C.vh5[C.vn] = P.V[4];
    C.vh6[C.vn] = P.V[5];
    C.vn++;
    // ---- autonomous fault detector: current-derivative jump on any line, or a collapse of lambda_2
    if (C.havePrev)
        for (int e = 0; e < 4; e++)
            if (std::fabs(Im[e] - C.prevIm[e]) / 1.0 > pr.didt)
                C.detect = true; // A per 1 ms tick
    real hmax = 0;
    for (int i = 0; i < C.hn; i++)
        hmax = std::max(hmax, C.hist[i]);
    if (hmax > real(1.0) && C.lam2 < real(0.5) * hmax)
        C.detect = true; // lambda_2 fell below half its recent maximum
    if (C.hn == 50) {
        for (int i = 0; i < 49; i++)
            C.hist[i] = C.hist[i + 1];
        C.hn = 49;
    }
    C.hist[C.hn++] = C.lam2;
    for (int e = 0; e < 7; e++)
        C.prevIm[e] = Im[e];
    C.havePrev = true;
    if (C.detect && !C.latched) {
        C.latched = true;
        C.acted = false;
        if (tms < pr.tfault)
            C.nFalse++;
        else if (C.tFirst < 0)
            C.tFirst = tms; // first detection at/after the fault; earlier ones are false alarms
    }
    if (C.latched && C.lam2 > real(pr.crit + pr.release_gap))
        C.latched = false;
    if (pr.mode != 0 && C.latched && C.lam2 < real(pr.crit)) {
        auto closeTie = [&](int e) {
            if (!P.closed[e] && C.nClosed < pr.budget) {
                C.nClosed++;
                P.closed[e] = true;
                P.tclose[e] = P.time;
                if (C.fired < 0)
                    C.fired = e;
            }
        };
        if (pr.mode == 1) {
            if (C.nClosed >= pr.budget)
                goto done;
            int e = select_tie(G, closedNow, C.lam2, C.nIter);
            if (e >= 0)
                closeTie(e);
        } else if (!C.acted) {
            int open[3], no = 0;
            for (int t = 0; t < 3; t++)
                if (!P.closed[4 + t])
                    open[no++] = 4 + t;
            if (no > 0) {
                if (pr.mode == 2)
                    closeTie(open[int(W.rng2.u() * no) % no]);
                else if (pr.mode == 3)
                    for (int i = 0; i < no; i++)
                        closeTie(open[i]);
                else if (pr.mode == 5) {
                    double p5 = 0, p6 = 0;
                    for (int i = 0; i < C.vn; i++) {
                        p5 = std::max(p5, C.vh5[i]);
                        p6 = std::max(p6, C.vh6[i]);
                    }
                    int bi = open[0];
                    double bs = -1e18;
                    for (int i = 0; i < no; i++) {
                        double sc = oracle_score(W, open[i], p5, p6);
                        if (sc > bs) {
                            bs = sc;
                            bi = open[i];
                        }
                    }
                    closeTie(bi);
                } else if (pr.mode == 4) {
                    int bi = open[0];
                    double bs = -1e9;
                    for (int i = 0; i < no; i++) {
                        double s = brute_score(W, open[i]);
                        if (s > bs) {
                            bs = s;
                            bi = open[i];
                        }
                    }
                    closeTie(bi);
                }
            }
            C.acted = true;
        }
    }
done:
    auto t1 = std::chrono::steady_clock::now();
    latUs = std::chrono::duration<double, std::micro>(t1 - t0).count();
}
static void world_step(World &W, double &lat) {
    apply_events(W);
    plant_step(W.P, W.pr);
    W.step++;
    if (W.step % 10 == 0)
        control_tick(W, lat);
}

// ================================================================ transient CSV
static void run_transient(const Params &pr) {
    World W(pr);
    settle(W);
    printf("t_ms,V1,V2,V3,V4,V5,V6,Ipump,I13,I24,I35,I46,I14,I34,I36,c13,c24,c35,c46,c14,c34,c36,lam2,"
           "latched,lat_us,fired,detect\n");
    int nsteps = int(pr.tend * 10 + 0.5);
    double lat = 0;
    for (int s = 0; s < nsteps; s++) {
        world_step(W, lat);
        double I[7];
        branch_currents(W.P, pr, I);
        printf("%.1f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f", W.step * 0.1, W.P.V[0], W.P.V[1], W.P.V[2],
               W.P.V[3], W.P.V[4], W.P.V[5], W.P.pumpOn ? W.P.Ip : 0.0);
        for (int e = 0; e < 7; e++)
            printf(",%.5f", I[e]);
        for (int e = 0; e < 7; e++)
            printf(",%d", W.P.closed[e] ? 1 : 0);
        bool tick = (W.step % 10 == 0);
        printf(",%.6f,%d,%.3f,%d,%d\n", double(W.C.lam2), W.C.latched ? 1 : 0, lat, tick ? W.C.fired : -1,
               tick && W.C.detect ? 1 : 0);
    }
}

// ================================================================ fault sweep: faults x random pump loads x
// controllers Controller set (equal budget of one tie unless stated):  0 legacy breaker | 1 spectral, 1 tie |
// 2 random, 1 tie | 3 brute-force ODE (40 ms V5+V6), 1 tie | 4 oracle for the recovery metric, 1 tie | 5
// spectral, unlimited ties | 6 close all ties (budget 3)
static const int CT_MODE[7] = {0, 1, 2, 4, 5, 1, 3}, CT_BUDGET[7] = {0, 1, 1, 1, 1, 99, 3};
static void run_sweep(Params base) {
    Rng loadRng(base.seed);
    printf("fault,isurge,ctrl,V5_pre,V6_pre,V5_final,V6_final,V5_min,V6_min,lam2_post,n_nodes_post,ties,n_"
           "ties,peak_tie_A,detect_ms,first_tie_ms,ms_over_imax,false_det\n");
    for (int f = 0; f < 4; f++)
        for (int li = 0; li < base.n; li++) {
            double isurge =
                li == 0 ? 12.0 / 1.8 : 2.0 + 8.0 * loadRng.u(); // load 0 = the nominal 1.8 ohm pump
            for (int ct = 0; ct < 7; ct++) {
                Params pr = base;
                pr.fault = f;
                pr.isurge = isurge;
                pr.mode = CT_MODE[ct];
                pr.budget = CT_BUDGET[ct];
                pr.scen = 1;
                pr.seed = base.seed + 1000 * f + li;
                World W(pr);
                settle(W);
                double v5pre = 0, v6pre = 0, v5min = 1e9, v6min = 1e9, f5 = 0, f6 = 0, peakTie = 0, overI = 0,
                       firstTie = -1, lat = 0;
                int nfin = 0;
                for (int s = 0; s < 1000; s++) {
                    world_step(W, lat);
                    double t = W.step * 0.1;
                    double I[7];
                    branch_currents(W.P, pr, I);
                    if (t > 15 && t <= 20) {
                        v5pre += W.P.V[4];
                        v6pre += W.P.V[5];
                        nfin++;
                    }
                    if (t > 20) {
                        v5min = std::min(v5min, W.P.V[4]);
                        v6min = std::min(v6min, W.P.V[5]);
                        for (int e = 4; e < 7; e++)
                            peakTie = std::max(peakTie, std::fabs(I[e]));
                        double mx = 0;
                        for (int e = 0; e < 4; e++)
                            mx = std::max(mx, std::fabs(I[e]));
                        if (mx > IMAX)
                            overI += 0.1;
                    }
                    if (t > 90) {
                        f5 += W.P.V[4];
                        f6 += W.P.V[5];
                    }
                    if (W.step % 10 == 0 && W.C.fired >= 0 && firstTie < 0)
                        firstTie = t;
                }
                double I[7];
                branch_currents(W.P, pr, I);
                bool cl[7];
                for (int e = 0; e < 7; e++)
                    cl[e] = W.P.closed[e];
                Graph G;
                build_graph(pr, cl, I, G);
                real l2 = G.n >= 2 ? G.lam[1] : real(0);
                int ties = 0, nt = 0;
                for (int t = 0; t < 3; t++)
                    if (cl[4 + t]) {
                        ties |= 1 << t;
                        nt++;
                    }
                printf("%d,%.4f,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%d,%d,%d,%.3f,%.1f,%.1f,%.1f,%d\n", f,
                       isurge, ct, v5pre / nfin, v6pre / nfin, f5 / 100, f6 / 100, v5min, v6min, double(l2),
                       G.n, ties, nt, peakTie, W.C.tFirst >= 0 ? W.C.tFirst - pr.tfault : -1.0,
                       firstTie >= 0 ? firstTie - pr.tfault : -1.0, overI, W.C.nFalse);
            }
        }
}

// ================================================================ batch interface: rank-one lambda_2 for
// caller-supplied Laplacians
static void run_secbatch() {
    int T;
    if (scanf("%d", &T) != 1)
        return;
    for (int t = 0; t < T; t++) {
        int n;
        if (scanf("%d", &n) != 1)
            return;
        real L[NMAX][NMAX];
        double x;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                if (scanf("%lf", &x) != 1)
                    return;
                L[i][j] = real(x);
            }
        int pi, qi;
        double dw;
        if (scanf("%d %d %lf", &pi, &qi, &dw) != 3)
            return;
        real lam[NMAX], U[NMAX][NMAX];
        eig_sym<real>(n, L, lam, U);
        int sw = g_jacobi_sweeps;
        real c[NMAX];
        for (int k = 0; k < n; k++) {
            real y = U[pi][k] - U[qi][k];
            c[k] = y * y;
        }
        int it;
        real l2 = secular_lambda2<real>(n, lam, c, real(dw), it);
        printf("%.9g %d %d\n", double(l2), it, sw);
    }
}

// ================================================================ benchmark
static volatile double g_sink = 0;
static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static void run_bench() {
    Rng rng(2024u);
    const int NT = 1000;
    double maxAbs = 0, maxRel = 0, maxAbs1 = 0;
    int itHist[16] = {0}, itHist1[16] = {0};
    int itMax = 0, capHit1 = 0, capHit3 = 0, nOK = 0;
    double itSum = 0, itSum1 = 0;
    static real Blam[NT][NMAX], BU[NT][NMAX][NMAX], Bc[NT][NMAX];
    static double Bdw[NT];
    int swNew = 0, swOldCap = 0;
    double swNewSum = 0, jacErrNew = 0, jacErrOld = 0;
    for (int t = 0; t < NT;) {
        double w[7] = {0};
        for (int e = 0; e < 4; e++)
            w[e] = 12.0 * (0.3 + 0.7 * rng.u());
        for (int e = 4; e < 7; e++)
            w[e] = (rng.u() < 0.3) ? 12.0 : 0.0;
        int e = int(rng.u() * 7) % 7;
        double dw;
        if (w[e] > 0)
            dw = -0.9 * w[e] + (12.0 + 0.9 * w[e]) * rng.u();
        else
            dw = 12.0 * (0.3 + 0.7 * rng.u());
        double Ld[NMAX][NMAX] = {}, Lp[NMAX][NMAX] = {}, ld[NMAX], Ud[NMAX][NMAX];
        for (int k = 0; k < 7; k++) {
            double ww = w[k], w2 = w[k] + (k == e ? dw : 0);
            int i = EA[k], j = EB[k];
            Ld[i][i] += ww;
            Ld[j][j] += ww;
            Ld[i][j] -= ww;
            Ld[j][i] -= ww;
            Lp[i][i] += w2;
            Lp[j][j] += w2;
            Lp[i][j] -= w2;
            Lp[j][i] -= w2;
        }
        double lt[NMAX], Ut[NMAX][NMAX], Ldc[NMAX][NMAX];
        memcpy(Ldc, Ld, sizeof Ld);
        eig_sym<double>(6, Ldc, ld, Ud);
        if (ld[1] < 0.05)
            continue;
        eig_sym<double>(6, Lp, lt, Ut);
        double ref = lt[1];
        real Lf[NMAX][NMAX], Lf2[NMAX][NMAX];
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++)
                Lf[i][j] = Lf2[i][j] = real(Ld[i][j]);
        eig_sym<real>(6, Lf, Blam[t], BU[t]);
        swNew = g_jacobi_sweeps;
        swNewSum += swNew;
        for (int k = 0; k < 6; k++)
            jacErrNew = std::max(jacErrNew, std::fabs(double(Blam[t][k]) - ld[k]));
        real l2o[NMAX], Uo[NMAX][NMAX];
        g_jacobi_abs_legacy = true;
        eig_sym<real>(6, Lf2, l2o, Uo);
        g_jacobi_abs_legacy = false;
        if (g_jacobi_sweeps >= 30)
            swOldCap++;
        for (int k = 0; k < 6; k++)
            jacErrOld = std::max(jacErrOld, std::fabs(double(l2o[k]) - ld[k]));
        int p = EA[e], q = EB[e];
        for (int k = 0; k < 6; k++) {
            real x = BU[t][p][k] - BU[t][q][k];
            Bc[t][k] = x * x;
        }
        Bdw[t] = dw;
        int it, it1;
        real l2 = secular_lambda2<real>(6, Blam[t], Bc[t], real(dw), it),
             l21 = secular_lambda2_v1<real>(6, Blam[t], Bc[t], real(dw), it1);
        double err = std::fabs(double(l2) - ref);
        maxAbs = std::max(maxAbs, err);
        maxRel = std::max(maxRel, err / ref);
        maxAbs1 = std::max(maxAbs1, std::fabs(double(l21) - ref));
        itHist[std::min(it, 15)]++;
        itHist1[std::min(it1, 15)]++;
        itMax = std::max(itMax, it);
        itSum += it;
        itSum1 += it1;
        if (it >= 12)
            capHit3++;
        if (it1 >= 12)
            capHit1++;
        nOK++;
        t++;
    }
    // Jacobi premature-exit audit: the same Laplacian scaled by 1e-4 (weights of a nearly-clamped network)
    double smallErrOld = 0, smallErrNew = 0;
    int smallSwOld = 0, smallSwNew = 0;
    for (int k = 0; k < 200; k++) {
        double w[7];
        for (int e = 0; e < 7; e++)
            w[e] = 1e-4 * (e < 4 ? 12.0 * (0.3 + 0.7 * rng.u()) : 12.0 * (rng.u() < 0.5));
        double Lr[NMAX][NMAX] = {}, lr[NMAX], Ur[NMAX][NMAX];
        for (int e = 0; e < 7; e++) {
            int i = EA[e], j = EB[e];
            Lr[i][i] += w[e];
            Lr[j][j] += w[e];
            Lr[i][j] -= w[e];
            Lr[j][i] -= w[e];
        }
        double Lc[NMAX][NMAX];
        memcpy(Lc, Lr, sizeof Lr);
        eig_sym<double>(6, Lc, lr, Ur);
        real Lf[NMAX][NMAX], Lg[NMAX][NMAX], lf[NMAX], Uf[NMAX][NMAX];
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++)
                Lf[i][j] = Lg[i][j] = real(Lr[i][j]);
        g_jacobi_abs_legacy = true;
        eig_sym<real>(6, Lf, lf, Uf);
        smallSwOld += g_jacobi_sweeps;
        for (int i = 0; i < 6; i++)
            smallErrOld = std::max(smallErrOld, std::fabs(double(lf[i]) - lr[i]) / (1e-4 * 12.0));
        g_jacobi_abs_legacy = false;
        eig_sym<real>(6, Lg, lf, Uf);
        smallSwNew += g_jacobi_sweeps;
        for (int i = 0; i < 6; i++)
            smallErrNew = std::max(smallErrNew, std::fabs(double(lf[i]) - lr[i]) / (1e-4 * 12.0));
    }
    const int REP = 200;
    double t0 = now_us();
    double acc = 0;
    for (int r = 0; r < REP; r++)
        for (int t = 0; t < NT; t++) {
            int it;
            acc += secular_lambda2<real>(6, Blam[t], Bc[t], real(Bdw[t]), it);
        }
    double t1 = now_us();
    g_sink = acc;
    double secNs = (t1 - t0) * 1000.0 / (double(REP) * NT);
    double Lsrc[NMAX][NMAX];
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++)
            Lsrc[i][j] = (i == j) ? 20.0 : (((i + j) & 1) ? -2.0 : -3.0);
    for (int i = 0; i < 6; i++) {
        double s = 0;
        for (int j = 0; j < 6; j++)
            if (j != i)
                s -= Lsrc[i][j];
        Lsrc[i][i] = s;
    }
    double tf0 = now_us();
    acc = 0;
    for (int r = 0; r < 100000; r++) {
        real A[NMAX][NMAX], l[NMAX], U[NMAX][NMAX];
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++)
                A[i][j] = real(Lsrc[i][j] * (1.0 + 1e-3 * (r & 7)));
        eig_sym<real>(6, A, l, U);
        acc += l[1];
    }
    double tf1 = now_us();
    g_sink = acc;
    double eigNs = (tf1 - tf0) * 1000.0 / 100000.0;
    const char *prec = sizeof(real) == 4 ? "float32" : "float64";
    printf("{\n  \"precision\": \"%s\",\n  \"n_trials\": %d,\n", prec, nOK);
    printf("  \"v3\": {\"max_abs_err\": %.3e, \"max_rel_err\": %.3e, \"iters_mean\": %.3f, \"iters_max\": "
           "%d, \"cap_hits\": %d, \"iter_hist\": [",
           maxAbs, maxRel, itSum / nOK, itMax, capHit3);
    for (int i = 0; i < 16; i++)
        printf("%d%s", itHist[i], i < 15 ? "," : "");
    printf("]},\n");
    printf("  \"v1\": {\"max_abs_err\": %.3e, \"iters_mean\": %.3f, \"cap_hits\": %d, \"iter_hist\": [",
           maxAbs1, itSum1 / nOK, capHit1);
    for (int i = 0; i < 16; i++)
        printf("%d%s", itHist1[i], i < 15 ? "," : "");
    printf("]},\n");
    printf("  \"jacobi_audit\": {\"sweeps_mean_relative_exit\": %.2f, "
           "\"trials_hitting_30_sweep_cap_with_legacy_absolute_exit\": %d, \"max_eig_err_relative_exit\": "
           "%.3e, \"max_eig_err_legacy_exit\": %.3e,\n",
           swNewSum / nOK, swOldCap, jacErrNew, jacErrOld);
    printf("     \"small_weight_matrices\": {\"scale\": 1e-4, \"mean_sweeps_legacy\": %.2f, "
           "\"mean_sweeps_relative\": %.2f, \"max_rel_eig_err_legacy\": %.3e, \"max_rel_eig_err_relative\": "
           "%.3e}},\n",
           smallSwOld / 200.0, smallSwNew / 200.0, smallErrOld, smallErrNew);
    printf("  \"secular_ns_per_call\": %.1f,\n  \"jacobi_eig6_ns_per_call\": %.1f\n}\n", secNs, eigNs);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: solver bench | secbatch | transient [options] | sweep [options]\n");
        return 1;
    }
    std::string cmd = argv[1];
    if (cmd == "bench") {
        run_bench();
        return 0;
    }
    if (cmd == "secbatch") {
        run_secbatch();
        return 0;
    }
    if (cmd == "transient" || cmd == "sweep") {
        Params pr;
        for (int i = 2; i + 1 < argc; i += 2) {
            std::string k = argv[i];
            double v = atof(argv[i + 1]);
            if (k == "--mode")
                pr.mode = int(v);
            else if (k == "--rline")
                pr.rline = v;
            else if (k == "--scen")
                pr.scen = int(v);
            else if (k == "--fault")
                pr.fault = int(v);
            else if (k == "--isurge")
                pr.isurge = v;
            else if (k == "--crit")
                pr.crit = v;
            else if (k == "--noise")
                pr.noise = v != 0;
            else if (k == "--tend")
                pr.tend = v;
            else if (k == "--ramp")
                pr.ramp_ms = v;
            else if (k == "--diode")
                pr.diode = v != 0;
            else if (k == "--didt")
                pr.didt = v;
            else if (k == "--nsub")
                pr.nsub = int(v);
            else if (k == "--n")
                pr.n = int(v);
            else if (k == "--budget")
                pr.budget = int(v);
            else if (k == "--seed")
                pr.seed = uint32_t(v);
            else {
                fprintf(stderr, "unknown option %s\n", k.c_str());
                return 1;
            }
        }
        if (cmd == "transient")
            run_transient(pr);
        else
            run_sweep(pr);
        return 0;
    }
    fprintf(stderr, "unknown command\n");
    return 1;
}
