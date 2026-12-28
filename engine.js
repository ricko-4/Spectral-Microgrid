// engine.js - physics and controller for the browser simulator.
// Straight port of solver.cpp in double precision: backward-Euler plant, tie soft-start,
// freewheel diode, fault detector, and the spectral / random / all-ties / brute-force controllers.
// It is inlined into index.html and mirrors the C++ build in solver.cpp.
(function (root) {
  "use strict";
  const VNOM = 12.0,
    RSRC = 0.15,
    CBUS = 1000e-6,
    RL5 = 6.0,
    LPUMP = 15e-3;
  const IMAX = 4.5,
    WTIE = 12.0,
    DT = 1e-4,
    TTHERM = 15e-3,
    VF = 0.7,
    GD = 50.0;
  const EA = [0, 1, 2, 3, 0, 2, 2],
    EB = [2, 3, 4, 5, 3, 3, 5];
  const ENAME = ["e13", "e24", "e35", "e46", "T14", "T34", "T36"];

  // ---- RNG: mulberry32 + Box-Muller (identical to solver.cpp)
  function Rng(seed) {
    this.s = seed >>> 0;
    this.has = false;
    this.spare = 0;
  }
  Rng.prototype.u = function () {
    this.s = (this.s + 0x6d2b79f5) >>> 0;
    let t = this.s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  Rng.prototype.gauss = function () {
    if (this.has) {
      this.has = false;
      return this.spare;
    }
    let u1 = this.u();
    const u2 = this.u();
    if (u1 < 1e-12) u1 = 1e-12;
    const m = Math.sqrt(-2.0 * Math.log(u1));
    this.spare = m * Math.sin(6.283185307179586 * u2);
    this.has = true;
    return m * Math.cos(6.283185307179586 * u2);
  };

  // ---- cyclic Jacobi eigensolver, symmetric n x n (n <= 6). A is an array of rows (destroyed).
  function eigSym(n, A) {
    const U = [];
    for (let i = 0; i < n; i++) {
      U.push(new Array(n).fill(0));
      U[i][i] = 1;
    }
    let frob2 = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) frob2 += A[i][j] * A[i][j];
    for (let sweep = 0; sweep < 30; sweep++) {
      let off = 0;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
      if (off <= 1e-30 * frob2) break; // relative Frobenius exit (the old absolute 1e-26 test is gone)
      for (let p = 0; p < n - 1; p++)
        for (let q = p + 1; q < n; q++) {
          if (Math.abs(A[p][q]) < 1e-30) continue;
          const theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
          const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
          const c = 1 / Math.sqrt(t * t + 1),
            s = t * c;
          for (let k = 0; k < n; k++) {
            const akp = A[k][p],
              akq = A[k][q];
            A[k][p] = c * akp - s * akq;
            A[k][q] = s * akp + c * akq;
          }
          for (let k = 0; k < n; k++) {
            const apk = A[p][k],
              aqk = A[q][k];
            A[p][k] = c * apk - s * aqk;
            A[q][k] = s * apk + c * aqk;
          }
          for (let k = 0; k < n; k++) {
            const ukp = U[k][p],
              ukq = U[k][q];
            U[k][p] = c * ukp - s * ukq;
            U[k][q] = s * ukp + c * ukq;
          }
        }
    }
    const idx = [];
    for (let i = 0; i < n; i++) idx.push(i);
    idx.sort((a, b) => A[a][a] - A[b][b]);
    const lam = new Array(n),
      Us = [];
    for (let i = 0; i < n; i++) Us.push(new Array(n));
    for (let k = 0; k < n; k++) {
      lam[k] = A[idx[k]][idx[k]];
      for (let i = 0; i < n; i++) Us[i][k] = U[i][idx[k]];
    }
    return { lam, U: Us };
  }

  // ---- rank-one secular solver: 2nd-smallest eigenvalue of L + dw a a^T (see solver.cpp for the derivation notes)
  function secularLambda2(n, lam, c, dw, tol, maxit) {
    tol = tol === undefined ? 1e-6 : tol;
    maxit = maxit === undefined ? 12 : maxit;
    let iters = 0;
    const ctol = 1e-14,
      d = [],
      p = [],
      pc = [];
    let csum = 0;
    const tolc = 1e-10 * (1 + lam[n - 1]);
    for (let k = 0; k < n; k++) {
      if (c[k] > ctol) {
        csum += c[k];
        const r = p.length;
        if (r > 0 && lam[k] - p[r - 1] <= tolc) {
          p[r - 1] = (p[r - 1] * pc[r - 1] + lam[k] * c[k]) / (pc[r - 1] + c[k]);
          pc[r - 1] += c[k];
          d.push(p[r - 1]);
        } else {
          p.push(lam[k]);
          pc.push(c[k]);
        }
      } else d.push(lam[k]);
    }
    d.sort((a, b) => a - b);
    const r = p.length,
      nd = d.length;
    if (r === 0 || dw === 0) return { value: n >= 2 ? (nd >= 2 ? d[1] : lam[1]) : 0, iters: 0 };
    function root(j) {
      let lo, hi, ia, ib;
      if (dw > 0) {
        ia = j;
        ib = j + 1 < r ? j + 1 : -1;
        lo = p[j];
        hi = ib >= 0 ? p[ib] : p[r - 1] + dw * csum;
      } else {
        ia = j > 0 ? j - 1 : -1;
        ib = j;
        lo = ia >= 0 ? p[ia] : 0;
        hi = p[j];
      }
      if (hi - lo <= tol) return 0.5 * (lo + hi);
      let gp = 0;
      const g = function (x) {
        const A = ia >= 0 ? x - p[ia] : 1,
          B = ib >= 0 ? p[ib] - x : 1;
        let so = 0,
          so2 = 0;
        for (let k = 0; k < r; k++) {
          if (k === ia || k === ib) continue;
          const dd = p[k] - x;
          so += pc[k] / dd;
          so2 += pc[k] / (dd * dd);
        }
        const h = 1 + dw * so;
        let val = A * B * h;
        const dA = ia >= 0 ? 1 : 0,
          dB = ib >= 0 ? -1 : 0;
        let der = (dA * B + A * dB) * h + A * B * dw * so2;
        if (ia >= 0) {
          val += -dw * pc[ia] * B;
          der += dw * pc[ia] * -dB;
        }
        if (ib >= 0) {
          val += dw * pc[ib] * A;
          der += dw * pc[ib] * dA;
        }
        gp = der;
        return val;
      };
      let x = p[j] + dw * pc[j];
      if (!(x > lo && x < hi)) x = 0.5 * (lo + hi);
      for (let it = 0; it < maxit; it++) {
        const gx = g(x);
        iters++;
        const ns = gp !== 0 ? gx / gp : 0;
        if (gp !== 0 && Math.abs(ns) <= tol && x - ns > lo && x - ns < hi) {
          x -= ns;
          break;
        }
        if (dw > 0 === gx > 0) hi = x;
        else lo = x;
        let xn = gp !== 0 ? x - ns : 0.5 * (lo + hi);
        if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
        x = xn;
        if (hi - lo <= tol) break;
      }
      return x;
    }
    const r1 = root(0);
    const best = d.slice(0, 2);
    best.push(r1);
    best.sort((a, b) => a - b);
    let cand = best.length >= 2 ? best[1] : 0;
    const need2 = nd === 0 || r1 <= d[0];
    if (need2 && r >= 2) {
      const r2 = root(1);
      const all = d.slice(0, 2);
      all.push(r1);
      all.push(r2);
      all.sort((a, b) => a - b);
      cand = all[1];
    }
    return { value: cand, iters };
  }

  // ---- Laplacian graph: nodes with a closed edge, plus nodes a standby tie can reach
  function buildGraph(prm, closed, Im) {
    const act = [false, false, false, false, false, false];
    for (let e = 0; e < 7; e++)
      if (closed[e]) {
        act[EA[e]] = true;
        act[EB[e]] = true;
      }
    for (let e = 4; e < 7; e++)
      if (!closed[e]) {
        act[EA[e]] = true;
        act[EB[e]] = true;
      }
    const map = [],
      nodes = [];
    let n = 0;
    for (let i = 0; i < 6; i++) {
      if (act[i]) {
        map.push(n++);
        nodes.push(i);
      } else map.push(-1);
    }
    const L = [];
    for (let i = 0; i < n; i++) L.push(new Array(n).fill(0));
    const w = new Array(7).fill(0);
    for (let e = 0; e < 7; e++) {
      if (!closed[e]) continue;
      if (e < 4) {
        const x = Im[e] / IMAX,
          h = 1 - x * x;
        w[e] = (VNOM / prm.rline) * (h > 0 ? h : 0);
      } else w[e] = WTIE;
      const i = map[EA[e]],
        j = map[EB[e]];
      L[i][i] += w[e];
      L[j][j] += w[e];
      L[i][j] -= w[e];
      L[j][i] -= w[e];
    }
    const eg = eigSym(n, L);
    return { n, map, nodes, w, lam: eg.lam, U: eg.U, lam2: n >= 2 ? eg.lam[1] : 0 };
  }
  // Selector: prefer ties that join two components, then the largest rank-one lambda_2,new; ties within 1 % resolved by list order.
  function selectTie(G, closed, lam2) {
    const l2n = [0, 0, 0],
      ok = [false, false, false],
      joins = [false, false, false],
      tolz = 1e-7;
    let nIter = 0;
    const cands = [null, null, null];
    for (let t = 0; t < 3; t++) {
      const e = 4 + t;
      if (closed[e]) continue;
      const p = G.map[EA[e]],
        q = G.map[EB[e]];
      if (p < 0 || q < 0) continue;
      const c = [];
      let cnull = 0;
      for (let k = 0; k < G.n; k++) {
        const x = G.U[p][k] - G.U[q][k];
        c.push(x * x);
        if (G.lam[k] < tolz) cnull += c[k];
      }
      const r = secularLambda2(G.n, G.lam, c, WTIE);
      nIter += r.iters;
      l2n[t] = r.value;
      joins[t] = cnull > 1e-6;
      ok[t] = true;
      cands[t] = { e, lam2new: r.value, dl: r.value - lam2, iters: r.iters, joins: joins[t] };
    }
    let anyJoin = false;
    for (let t = 0; t < 3; t++) if (ok[t] && joins[t]) anyJoin = true;
    let best = -1;
    for (let t = 0; t < 3; t++) if (ok[t] && joins[t] === anyJoin && l2n[t] > best) best = l2n[t];
    let pick = -1;
    if (anyJoin || best - lam2 > 1e-6)
      for (let t = 0; t < 3; t++)
        if (ok[t] && joins[t] === anyJoin && l2n[t] >= 0.99 * best) {
          pick = 4 + t;
          break;
        }
    return { pick, nIter, cands };
  }

  // ---- plant (backward Euler, soft-start ties, freewheel diode)
  function gedge(S, prm, e, t) {
    if (!S.closed[e]) return 0;
    let g = e < 4 ? 1 / prm.rline : WTIE;
    if (e >= 4 && prm.rampMs > 0) {
      const f = (t - S.tclose[e]) / (prm.rampMs * 1e-3);
      g *= f < 0 ? 0 : f > 1 ? 1 : f;
    }
    return g;
  }
  function branchCurrents(S, prm) {
    const I = new Array(7);
    for (let e = 0; e < 7; e++) I[e] = gedge(S, prm, e, S.time) * (S.V[EA[e]] - S.V[EB[e]]);
    return I;
  }
  function solve6(A) {
    for (let c = 0; c < 6; c++) {
      let p = c;
      for (let r = c + 1; r < 6; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      if (p !== c) {
        const t = A[c];
        A[c] = A[p];
        A[p] = t;
      }
      const dv = A[c][c];
      for (let k = c; k < 7; k++) A[c][k] /= dv;
      for (let r = 0; r < 6; r++)
        if (r !== c) {
          const f = A[r][c];
          if (f !== 0) for (let k = c; k < 7; k++) A[r][k] -= f * A[c][k];
        }
    }
    return A.map((r) => r[6]);
  }
  function beStep(S, prm, h) {
    const te = S.time + h,
      g = [];
    for (let e = 0; e < 7; e++) g.push(gedge(S, prm, e, te));
    const rp = VNOM / prm.isurge,
      Lh = LPUMP / h,
      beta = 1 / (Lh + rp),
      a = Lh * beta;
    for (let pass = 0; pass < 2; pass++) {
      const diodeOn = pass === 1,
        A = [];
      for (let i = 0; i < 6; i++) A.push(new Array(7).fill(0));
      for (let i = 0; i < 6; i++) {
        A[i][i] += CBUS / h;
        A[i][6] += (CBUS / h) * S.V[i];
      }
      for (let i = 0; i < 2; i++) {
        A[i][i] += 1 / RSRC;
        A[i][6] += VNOM / RSRC;
      }
      A[4][4] += 1 / RL5;
      for (let e = 0; e < 7; e++)
        if (g[e] > 0) {
          const i = EA[e],
            j = EB[e];
          A[i][i] += g[e];
          A[j][j] += g[e];
          A[i][j] -= g[e];
          A[j][i] -= g[e];
        }
      if (S.pumpOn) {
        A[5][5] += beta;
        A[5][6] -= a * S.Ip;
      }
      if (diodeOn) {
        A[5][5] += GD;
        A[5][6] -= GD * VF;
      }
      const x = solve6(A);
      if (!prm.diode || diodeOn || x[5] >= -VF) {
        for (let i = 0; i < 6; i++) S.V[i] = x[i];
        if (S.pumpOn) S.Ip = beta * x[5] + a * S.Ip;
        S.diodeOn = diodeOn;
        break;
      }
    }
    S.time = te;
  }
  function thermalBreaker(S, prm, log, tms) {
    const I = branchCurrents(S, prm);
    for (let e = 0; e < 4; e++) {
      if (!S.closed[e]) continue;
      if (Math.abs(I[e]) > IMAX) {
        S.therm[e] += DT;
        if (S.therm[e] >= TTHERM) {
          S.closed[e] = false;
          if (log) log.push({ t: tms, e });
        }
      } else S.therm[e] = 0;
    }
  }
  function plantStep(S, prm, log, tms) {
    for (let i = 0; i < prm.nsub; i++) beStep(S, prm, DT / prm.nsub);
    thermalBreaker(S, prm, log, tms);
  }
  function cloneState(S) {
    return {
      V: S.V.slice(),
      Ip: S.Ip,
      time: S.time,
      therm: S.therm.slice(),
      tclose: S.tclose.slice(),
      closed: S.closed.slice(),
      pumpOn: S.pumpOn,
      diodeOn: false,
    };
  }
  function bruteScore(S, prm, tie) {
    const Q = cloneState(S);
    Q.closed[tie] = true;
    Q.tclose[tie] = Q.time;
    let acc = 0,
      cnt = 0;
    for (let s = 0; s < 400; s++) {
      plantStep(Q, prm);
      if (s >= 380) {
        acc += Q.V[4] + Q.V[5];
        cnt++;
      }
    }
    return acc / cnt;
  }

  // Mode 5 oracle: 80 ms forward simulation, J = min(V5/(0.9 V5pre), V6/(0.8 V6pre)) on the mean of the last 5 ms (pre-fault V = max of last 50 ticks)
  function oracleScore(S, prm, tie, v5pre, v6pre) {
    const Q = cloneState(S);
    Q.closed[tie] = true;
    Q.tclose[tie] = Q.time;
    let a5 = 0,
      a6 = 0,
      cnt = 0;
    for (let s = 0; s < 800; s++) {
      plantStep(Q, prm);
      if (s >= 750) {
        a5 += Q.V[4];
        a6 += Q.V[5];
        cnt++;
      }
    }
    const m5 = v5pre > 0.5 ? a5 / cnt / (0.9 * v5pre) : 1e3,
      m6 = v6pre > 0.5 ? a6 / cnt / (0.8 * v6pre) : 1e3;
    return Math.min(m5, m6) + (1e-6 * (a5 + a6)) / cnt;
  }
  function Sim(opts) {
    this.prm = Object.assign(
      {
        rline: 1.0,
        isurge: 12.0 / 1.8,
        crit: 0.5,
        releaseGap: 0.15,
        mode: 1,
        noise: true,
        rampMs: 1.0,
        diode: true,
        didt: 1.0,
        nsub: 5,
        scen: -1,
        fault: 1,
        tfault: 20.0,
        seed: 12345,
        budget: 99,
        measureLatency: false,
        latReps: 100,
      },
      opts || {},
    );
    this.reset();
  }
  Sim.prototype.reset = function () {
    const prm = this.prm;
    this.S = {
      V: [0, 0, 0, 0, 0, 0],
      Ip: 0,
      time: 0,
      therm: [0, 0, 0, 0],
      tclose: [0, 0, 0, 0, 0, 0, 0],
      closed: [true, true, true, true, false, false, false],
      pumpOn: prm.scen === 1,
      diodeOn: false,
    };
    this.rng = new Rng(prm.seed);
    this.rng2 = new Rng((prm.seed ^ 0x9e3779b9) >>> 0);
    this.C = {
      latched: false,
      acted: false,
      havePrev: false,
      detect: false,
      hist: [],
      prevIm: new Array(7).fill(0),
      tFirst: -1,
      nFalse: 0,
      nClosed: 0,
      vh5: [],
      vh6: [],
    };
    this.lam2 = 0;
    this.lat = 0;
    this.fired = -1;
    this.nIter = 0;
    this.step = 0;
    this.events = [];
    this.tripLog = [];
    this.tieLog = [];
    this.cands = [null, null, null];
    for (let i = 0; i < 2000; i++) for (let k = 0; k < prm.nsub; k++) beStep(this.S, prm, DT / prm.nsub);
    this.S.therm = [0, 0, 0, 0];
    this.S.time = 0;
    this.fiedler = null;
    this.nodesActive = [0, 1, 2, 3, 4, 5];
    this.lastCore = null;
    const G = buildGraph(prm, this.S.closed.slice(), branchCurrents(this.S, prm));
    this.lam2 = G.lam2;
    this.lastCore = G;
    this.updateFiedler(G);
  };
  // accessors the UI reads
  Object.defineProperties(Sim.prototype, {
    V: {
      get() {
        return this.S.V;
      },
    },
    Ip: {
      get() {
        return this.S.Ip;
      },
    },
    closed: {
      get() {
        return this.S.closed;
      },
    },
    pumpOn: {
      get() {
        return this.S.pumpOn;
      },
    },
    alarm: {
      get() {
        return this.C.latched;
      },
    },
    therm: {
      get() {
        return this.S.therm;
      },
    },
    detected: {
      get() {
        return this.C.detect;
      },
    },
  });
  Sim.prototype.currents = function () {
    return branchCurrents(this.S, this.prm);
  };
  Sim.prototype.tMs = function () {
    return this.step * 0.1;
  };
  Sim.prototype.openLine = function (e) {
    if (this.S.closed[e]) {
      this.S.closed[e] = false;
      this.tripLog.push({ t: this.tMs(), e, fault: true });
    }
  };
  Sim.prototype.startPump = function () {
    this.S.pumpOn = true;
  };
  Sim.prototype.setRline = function (r) {
    this.prm.rline = r;
  };
  Sim.prototype.updateFiedler = function (G) {
    const f = [null, null, null, null, null, null];
    if (G.n >= 2) {
      const sgn = G.U[0][1] < 0 ? -1 : 1;
      for (let k = 0; k < G.n; k++) f[G.nodes[k]] = sgn * G.U[k][1];
    }
    this.fiedler = f;
    this.nodesActive = G.nodes;
  };
  Sim.prototype.applyScenario = function () {
    // batch scenarios (tests/sweeps); the UI uses events[] instead
    const prm = this.prm,
      t = this.step * 0.1,
      tf = prm.tfault,
      hit = (x) => Math.abs(t - x) < 1e-9;
    if (prm.scen === 0 && hit(tf)) this.S.pumpOn = true;
    if (prm.scen === 2) {
      if (hit(tf)) this.S.pumpOn = true;
      if (hit(tf + 5)) this.S.closed[prm.fault] = false;
    }
    if (prm.scen === 1 && hit(tf)) this.S.closed[prm.fault] = false;
  };
  Sim.prototype.controlTick = function () {
    const prm = this.prm,
      S = this.S,
      C = this.C,
      I = branchCurrents(S, prm),
      Im = new Array(7);
    for (let e = 0; e < 7; e++) Im[e] = I[e] + (prm.noise ? 0.008 * this.rng.gauss() : 0);
    const closedNow = S.closed.slice();
    const work = () => buildGraph(prm, closedNow, Im);
    let G = work();
    if (prm.measureLatency && this.step % 100 === 0) {
      const reps = prm.latReps,
        t0 = performance.now();
      let sel = null;
      for (let r = 0; r < reps; r++) {
        G = work();
        if (prm.mode === 1 && G.lam2 < prm.crit) sel = selectTie(G, closedNow, G.lam2);
      }
      this.lat = ((performance.now() - t0) * 1000) / reps;
    }
    this.lam2 = G.lam2;
    this.lastCore = G;
    this.updateFiedler(G);
    this.fired = -1;
    this.nIter = 0;
    C.detect = false;
    const tms = this.step * 0.1;
    if (C.vh5.length === 50) {
      C.vh5.shift();
      C.vh6.shift();
    }
    C.vh5.push(S.V[4]);
    C.vh6.push(S.V[5]);
    if (C.havePrev) for (let e = 0; e < 4; e++) if (Math.abs(Im[e] - C.prevIm[e]) > prm.didt) C.detect = true;
    let hmax = 0;
    for (const h of C.hist) hmax = Math.max(hmax, h);
    if (hmax > 1.0 && this.lam2 < 0.5 * hmax) C.detect = true;
    if (C.hist.length === 50) C.hist.shift();
    C.hist.push(this.lam2);
    for (let e = 0; e < 7; e++) C.prevIm[e] = Im[e];
    C.havePrev = true;
    if (C.detect && !C.latched) {
      C.latched = true;
      C.acted = false;
      this.detectLog = this.detectLog || [];
      this.detectLog.push(tms);
      if (tms < prm.tfault && prm.scen >= 0) C.nFalse++;
      else if (C.tFirst < 0) C.tFirst = tms;
    }
    if (C.latched && this.lam2 > prm.crit + prm.releaseGap) C.latched = false;
    if (prm.mode !== 0 && C.latched && this.lam2 < prm.crit) {
      const closeTie = (e) => {
        if (!S.closed[e] && C.nClosed < prm.budget) {
          C.nClosed++;
          S.closed[e] = true;
          S.tclose[e] = S.time;
          if (this.fired < 0) this.fired = e;
          this.tieLog.push({ t: tms, e });
        }
      };
      if (prm.mode === 1) {
        if (C.nClosed >= prm.budget) return;
        const r = selectTie(G, closedNow, this.lam2);
        this.nIter = r.nIter;
        this.cands = r.cands;
        if (r.pick >= 0) closeTie(r.pick);
      } else if (!C.acted) {
        const open = [];
        for (let t = 0; t < 3; t++) if (!S.closed[4 + t]) open.push(4 + t);
        if (open.length > 0) {
          if (prm.mode === 2) closeTie(open[Math.floor(this.rng2.u() * open.length) % open.length]);
          else if (prm.mode === 3) open.forEach(closeTie);
          else if (prm.mode === 5) {
            const p5 = Math.max(0, ...C.vh5),
              p6 = Math.max(0, ...C.vh6);
            let bi = open[0],
              bs = -1e18;
            for (const e of open) {
              const sc = oracleScore(S, prm, e, p5, p6);
              if (sc > bs) {
                bs = sc;
                bi = e;
              }
            }
            closeTie(bi);
          } else if (prm.mode === 4) {
            let bi = open[0],
              bs = -1e9;
            for (const e of open) {
              const s = bruteScore(S, prm, e);
              if (s > bs) {
                bs = s;
                bi = e;
              }
            }
            closeTie(bi);
          }
        }
        C.acted = true;
      }
    }
  };
  Sim.prototype.advance = function () {
    for (const ev of this.events)
      if (!ev.done && this.step === ev.step) {
        ev.done = true;
        if (ev.pump) this.startPump();
        if (ev.fault !== undefined && ev.fault !== false) this.openLine(ev.fault === true ? 1 : ev.fault);
      }
    if (this.prm.scen >= 0) this.applyScenario();
    plantStep(this.S, this.prm, this.tripLog, this.tMs());
    this.step++;
    if (this.step % 10 === 0) this.controlTick();
  };

  root.GridEngine = {
    Sim,
    Rng,
    eigSym,
    secularLambda2,
    buildGraph,
    selectTie,
    EA,
    EB,
    ENAME,
    IMAX,
    VNOM,
    WTIE,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = root.GridEngine;
})(typeof window !== "undefined" ? window : globalThis);
