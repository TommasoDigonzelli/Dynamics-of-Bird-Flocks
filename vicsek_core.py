"""Modello di Vicsek 2D"""

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree


class Vicsek:
    """
    Rumore come in Vicsek et al. 1995: xi_i uniforme in [-eta/2, eta/2], eta in [0, 2*pi].

    interaction = "metric":      vicini = tutte le particelle entro r (Vicsek 1995)
    interaction = "topological": vicini = le k particelle più vicine (Ballerini et al. 2008)
    """

    def __init__(self, N=None, rho=None, L=None, eta=1.0, v0=0.03, r=1.0, dt=1.0,
                 seed=None, ordered_start=False, interaction="metric", k=7):
        if L is not None and rho is not None:
            N = int(round(rho * L**2))
        elif N is None or (L is None and rho is None):
            raise ValueError("servono due tra N, rho, L")
        self.N = int(N)
        self.L = float(L) if L is not None else float(np.sqrt(self.N / rho))
        self.rho = self.N / self.L**2
        self.eta, self.v0, self.r, self.dt = float(eta), float(v0), float(r), float(dt)
        self.interaction, self.k = interaction, int(k)
        self.n_neigh = np.nan  # vicini medi per particella nell'ultimo passo (esclusa la particella stessa)
        self.rng = np.random.default_rng(seed)
        self.x = self.rng.uniform(0, self.L, size=(self.N, 2))
        self.theta = np.zeros(self.N) if ordered_start else self.rng.uniform(-np.pi, np.pi, self.N)
        self.t = 0

    # --- vicini: k-d tree con condizioni periodiche (boxsize=L) ---
    def neighbour_pairs(self):
        tree = cKDTree(self.x, boxsize=self.L)
        return tree.query_pairs(self.r, output_type="ndarray")  # coppie i<j con |xi-xj|<=r

    # --- k vicini: k-d tree con condizioni periodiche (boxsize=L) ---
    def topological_neighbours(self, k):
        tree = cKDTree(self.x, boxsize=self.L)
        _, idx = tree.query(self.x, k=k + 1)   # idx[i] = [i, primo vicino, ..., k-esimo vicino]
        return idx.reshape(self.N, k + 1)      # forma (N, k+1) anche per k = 0

    def step(self):
        c, s = np.cos(self.theta), np.sin(self.theta)
        # 1) somma dei VETTORI e^{i theta_j} sui vicini, particella stessa inclusa
        if self.interaction == "metric":
            # coppie (i, j) con |xi - xj| <= r, ognuna una volta: si somma in entrambi i versi
            C, S = c.copy(), s.copy()
            pairs = self.neighbour_pairs()
            if len(pairs):
                i, j = pairs[:, 0], pairs[:, 1]
                C += np.bincount(i, weights=c[j], minlength=self.N) + np.bincount(j, weights=c[i], minlength=self.N)
                S += np.bincount(i, weights=s[j], minlength=self.N) + np.bincount(j, weights=s[i], minlength=self.N)
            self.n_neigh = 2 * len(pairs) / self.N   # ogni coppia conta per entrambe le particelle
        else:
            # k vicini più vicini: idx ha k+1 colonne, la prima è la particella stessa
            # (relazione non simmetrica: j vicino di i non implica i vicino di j)
            idx = self.topological_neighbours(self.k)
            C, S = c[idx].sum(axis=1), s[idx].sum(axis=1)
            self.n_neigh = float(self.k)
        # 2) nuova direzione = arg della somma + rumore uniforme in [-eta/2, eta/2]
        self.theta = np.arctan2(S, C) + self.rng.uniform(-self.eta / 2, self.eta / 2, self.N)
        # 3) spostamento con la NUOVA velocità (come Vicsek 1995), poi modulo L
        self.x += self.v0 * self.dt * np.column_stack((np.cos(self.theta), np.sin(self.theta)))
        self.x %= self.L
        self.x[self.x >= self.L] = 0.0  # x % L può restituire L per arrotondamento
        self.t += 1

    def phi(self):
        """Parametro d'ordine istantaneo |sum_j e^{i theta_j}| / N."""
        return float(np.abs(np.exp(1j * self.theta).mean()))

    def mean_direction(self):
        return float(np.angle(np.exp(1j * self.theta).mean()))

    def run(self, nsteps, record=True):
        out = np.empty(nsteps) if record else None
        for k in range(nsteps):
            self.step()
            if record:
                out[k] = self.phi()
        return out


def moments(phi_series, L):
    """<phi>, chi = L^2 (<phi^2>-<phi>^2) come in Vicsek & Zafeiris (eq. 4), Binder G = 1 - <phi^4>/(3<phi^2>^2)."""
    p = np.asarray(phi_series, dtype=float)
    m1, m2, m4 = p.mean(), (p**2).mean(), (p**4).mean()
    return dict(phi=m1, phi2=m2, phi4=m4, chi=L**2 * (m2 - m1**2), G=1 - m4 / (3 * m2**2))


def run_point(cfg):
    """Una simulazione indipendente: transiente scartato, poi misura."""

    sim = Vicsek(N=cfg.get("N"), rho=cfg.get("rho"), L=cfg.get("L"), eta=cfg["eta"],
                 v0=cfg["v0"], r=cfg.get("r", 1.0), seed=cfg["seed"],
                 ordered_start=cfg.get("ordered_start", False),
                 interaction=cfg.get("interaction", "metric"), k=cfg.get("k", 7))
    sim.run(cfg["n_trans"], record=False)
    every = cfg.get("every", 1)
    phis = np.empty(cfg["n_meas"] // every)
    neigh = np.empty(len(phis))
    for m in range(len(phis)):
        sim.run(every, record=False)
        phis[m] = sim.phi()
        neigh[m] = sim.n_neigh
    out = moments(phis, sim.L)
    out.update(N=sim.N, L=sim.L, rho=sim.rho, n_neigh=float(neigh.mean()))
    return out


def run_snapshot(cfg):
    """Evolve per cfg['nsteps'] passi e restituisce lo stato finale e la serie phi(t)."""

    sim = Vicsek(N=cfg.get("N"), rho=cfg.get("rho"), L=cfg.get("L"), eta=cfg["eta"],
                 v0=cfg["v0"], r=cfg.get("r", 1.0), seed=cfg["seed"],
                 ordered_start=cfg.get("ordered_start", False),
                 interaction=cfg.get("interaction", "metric"), k=cfg.get("k", 7))
    phis = sim.run(cfg["nsteps"])
    return dict(x=sim.x.copy(), theta=sim.theta.copy(), L=sim.L, N=sim.N, phi_t=phis)


def parallel_map(func, items, n_jobs=None):
    n_jobs = n_jobs or os.cpu_count() or 1
    if n_jobs == 1 or len(items) == 1:
        return [func(c) for c in items]
    with ProcessPoolExecutor(max_workers=min(n_jobs, len(items))) as ex:
        return list(ex.map(func, items, chunksize=1))


def sweep(cfgs, n_jobs=None, cache_dir="data", tag="sweep"):
    """Esegue run_point su una lista di configurazioni, in parallelo"""

    key = hashlib.md5(json.dumps([cfgs, "chi=L2"], sort_keys=True).encode()).hexdigest()[:10]
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{tag}_{key}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    res = parallel_map(run_point, cfgs, n_jobs)
    rows = [{**c, **{k: float(v) for k, v in r.items()}} for c, r in zip(cfgs, res)]
    with open(path, "w") as f:
        json.dump(rows, f)
    return rows


def aggregate(rows, by, over="seed", fields=("phi", "chi", "G")):
    """Media sui semi"""
    groups = {}
    for r in rows:
        k = tuple(r[b] for b in by) if isinstance(by, (tuple, list)) else r[by]
        groups.setdefault(k, []).append(r)
    out = {}
    for k, rs in sorted(groups.items()):
        d = {}
        for f in fields:
            v = np.array([r[f] for r in rs])
            d[f] = (v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
        out[k] = d
    return out