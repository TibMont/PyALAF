"""This is a helper module used to realize a constrained feature search for the maximum of the
acquisition function when Particle Swarm Optimization is used.

Code generated with Claude Opus 5.5
"""

from dataclasses import dataclass
from typing import Callable, Optional
import warnings

import numpy as np
from scipy.stats.qmc import scale

DEFAULT_CONSTRAINT_OPS = {
    'sum_idx': None,          # e.g. [0, 1, 2]; None = box bounds only
    'max_sum': 1.0,
    'method': 'map',          # 'map' | 'penalty'
    'penalty_weight': 1e3,
}

@dataclass
class PSOSetup:
    bounds: tuple                       # bounds for GlobalBestPSO
    init_pos: np.ndarray                # initial particle positions (in PSO space)
    mode: str = 'box'                   # 'box' | 'map' | 'penalty'
    smap: Optional[SimplexMap] = None
    penalty_weight: float = 1e3

    def wrap_cost(self, f):
        """Wraps a cost function defined in feature space for the PSO."""
        if self.mode == 'map':
            return MappedCost(f, self.smap)
        if self.mode == 'penalty':
            return PenalizedCost(f, self.smap, self.penalty_weight)
        return f

    def to_x(self, P):
        """Converts PSO positions to feature space."""
        P = np.atleast_2d(np.asarray(P, float))
        return self.smap.to_x(P) if self.mode == 'map' else P

class SimplexMap:
    """
    Maps u in [0, 1]^n_dims onto the feasible region
        lower_i <= x_i <= upper_i,  sum(x_i) <= max_sum   for i in sum_idx
        low_j   <= x_j <= high_j                           for all other j
    All constraints are satisfied exactly for every u.
    """

    def __init__(self, n_dims, sum_idx, max_sum=1.0, lower=None, upper=None,
                 other_bounds=None):
        self.n_dims = n_dims
        self.sum_idx = np.asarray(sum_idx, dtype=int)
        if len(set(self.sum_idx.tolist())) != len(self.sum_idx):
            raise ValueError(f"sum_idx contains duplicates: {list(sum_idx)}")
        if ((self.sum_idx < 0) | (self.sum_idx >= n_dims)).any():
            raise ValueError(f"sum_idx {list(sum_idx)} out of range for {n_dims} dimensions")
        self.other_idx = np.array([i for i in range(n_dims) if i not in set(self.sum_idx)],
                                  dtype=int)
        k = len(self.sum_idx)
        self.lo = np.zeros(k) if lower is None else np.asarray(lower, float)
        self.hi = np.full(k, np.inf) if upper is None else np.asarray(upper, float)
        if (self.hi < self.lo).any():
            raise ValueError("upper bounds must be >= lower bounds")
        self.max_sum = float(max_sum)
        self.budget = self.max_sum - self.lo.sum()
        if self.budget < 0:
            raise ValueError(f"Lower bounds of the sum features add up to {self.lo.sum():.4g} "
                             f"> max_sum={self.max_sum}; no feasible point exists")
        if self.hi.sum() <= self.max_sum:
            warnings.warn(f"Upper bounds of the sum features add up to {self.hi.sum():.4g} "
                          f"<= max_sum={self.max_sum}; the sum constraint is never active")
        other_bounds = other_bounds or {}
        self.o_lo = np.array([other_bounds.get(i, (0.0, 1.0))[0] for i in self.other_idx], float)
        self.o_hi = np.array([other_bounds.get(i, (0.0, 1.0))[1] for i in self.other_idx], float)

    @property
    def u_bounds(self):
        return np.zeros(self.n_dims), np.ones(self.n_dims)

    def to_x(self, u):
        u = np.clip(np.atleast_2d(np.asarray(u, float)), 0.0, 1.0)
        x = np.empty_like(u)
        remaining = np.full(len(u), self.budget)
        for j, i in enumerate(self.sum_idx):
            cap = np.minimum(remaining, self.hi[j] - self.lo[j])
            y = cap * u[:, i]
            x[:, i] = self.lo[j] + y
            remaining = remaining - y
        if len(self.other_idx):
            x[:, self.other_idx] = self.o_lo + u[:, self.other_idx] * (self.o_hi - self.o_lo)
        return x

    def to_u(self, x):
        """Inverse of to_x (e.g. for starting points or polishing)."""
        x = np.atleast_2d(np.asarray(x, float))
        u = np.zeros_like(x)
        remaining = np.full(len(x), self.budget)
        for j, i in enumerate(self.sum_idx):
            y = np.clip(x[:, i] - self.lo[j], 0.0, None)
            cap = np.minimum(remaining, self.hi[j] - self.lo[j])
            safe = np.where(cap > 1e-12, cap, 1.0)
            u[:, i] = np.where(cap > 1e-12, y / safe, 0.0)
            remaining = remaining - y
        if len(self.other_idx):
            width = self.o_hi - self.o_lo
            safe = np.where(width > 0, width, 1.0)
            u[:, self.other_idx] = np.where(width > 0,
                                            (x[:, self.other_idx] - self.o_lo) / safe, 0.0)
        return np.clip(u, 0.0, 1.0)

    def warp(self, v):
        """
        Pre-warp v in [0, 1]^n_dims so that uniform v gives (approximately) uniform x
        in the constrained region: u_j ~ Beta(1, k - j) for the j-th sum feature.
        Exact without upper bounds, approximate with them.
        """
        v = np.atleast_2d(np.asarray(v, float))
        u = v.copy()
        k = len(self.sum_idx)
        for j, i in enumerate(self.sum_idx):
            u[:, i] = 1.0 - (1.0 - v[:, i]) ** (1.0 / (k - j))
        return u

    def violation(self, x):
        """Total constraint violation per row (0 if feasible)."""
        x = np.atleast_2d(np.asarray(x, float))
        xs = x[:, self.sum_idx]
        v = np.clip(xs.sum(axis=1) - self.max_sum, 0.0, None)
        v += np.clip(self.lo - xs, 0.0, None).sum(axis=1)
        v += np.clip(xs - self.hi, 0.0, None).sum(axis=1)
        if len(self.other_idx):
            xo = x[:, self.other_idx]
            v += np.clip(self.o_lo - xo, 0.0, None).sum(axis=1)
            v += np.clip(xo - self.o_hi, 0.0, None).sum(axis=1)
        return v


class MappedCost:
    """Cost in unit-cube coordinates: evaluates f at smap.to_x(U)."""

    def __init__(self, f, smap):
        self.f = f
        self.smap = smap

    def __call__(self, U, **kwargs):
        return self.f(self.smap.to_x(U), **kwargs)


class PenalizedCost:
    """Cost in feature space with a penalty for constraint violations."""

    def __init__(self, f, smap, weight):
        self.f = f
        self.smap = smap
        self.weight = weight

    def __call__(self, X, **kwargs):
        return self.f(X, **kwargs) + self.weight * self.smap.violation(X)

def build_pso_setup(lim, sampler, n_particles, constraint_ops=None):
    """
    Prepares bounds, initial positions and cost wrapping for GlobalBestPSO.

    lim : np.ndarray
        (lower, upper) bounds per dimension in feature space
    sampler : scipy.stats.qmc sampler with d = number of dimensions
        Sampling method for creating initial data
    constraint_ops : dict, optional
        Dictionary with keys sum_idx, max_sum, method, penalty_weight.
        If keywords are not provided DEFAULT_CONSTRAINT_OPS options are used.
        "None" uses box bounds only and no additional constraint on the features.
    """
    constraint_ops = constraint_ops or {}
    unknown = set(constraint_ops) - set(DEFAULT_CONSTRAINT_OPS)
    if unknown:
        raise ValueError(f"constraint_ops: unknown keys {sorted(unknown)}, "
                         f"allowed are {sorted(DEFAULT_CONSTRAINT_OPS)}")
    ops = {**DEFAULT_CONSTRAINT_OPS, **constraint_ops}

    lb = np.asarray(lim[0], float)
    ub = np.asarray(lim[1], float)
    v = sampler.random(n_particles)

    # box bounds only
    if ops['sum_idx'] is None:
        return PSOSetup(bounds=(lb, ub), init_pos=scale(v, lb, ub), mode='box')

    if ops['method'] not in ('map', 'penalty'):
        raise ValueError(f"constraint_ops: 'method' must be 'map' or 'penalty', "
                         f"got {ops['method']!r}")

    sum_idx = list(ops['sum_idx'])
    others = [i for i in range(len(lb)) if i not in set(sum_idx)]
    smap = SimplexMap(n_dims=len(lb), sum_idx=sum_idx, max_sum=ops['max_sum'],
                      lower=lb[sum_idx], upper=ub[sum_idx],
                      other_bounds={i: (lb[i], ub[i]) for i in others})
    constraint_active = smap.hi.sum() > smap.max_sum    #Test if features actually hit the constraint
    u0 = smap.warp(v) if constraint_active else v       # inactive: identical to qmc.scale
                                                        # active: space-filling and feasible data points

    if ops['method'] == 'map':
        return PSOSetup(bounds=smap.u_bounds, init_pos=u0, mode='map', smap=smap)

    # penalty: search in feature space, start from feasible points
    return PSOSetup(bounds=(lb, ub), init_pos=smap.to_x(u0), mode='penalty',
                    smap=smap, penalty_weight=ops['penalty_weight'])
