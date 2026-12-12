"""Size-distribution bases: dV/dln r = sum_j a_j B_j(ln r), each B_j of unit integral.

With B_j normalized to unit integral in ln r, a_j is the volume concentration
of function j (um^3 cm^-3 when the kernels are in 1/um and optics in Mm^-1).
Every basis carries a group label per function (e.g. 'fine', 'coarse') so that
shape parameters can be assigned per group.
"""
import numpy as np


class SizeBasis:
    """Common interface: names, groups, ln r support, and evaluation on a grid."""

    names: tuple
    groups: tuple

    @property
    def n(self):
        return len(self.names)

    def support_lnr(self):
        """(lo, hi) in ln(r/um) outside which every function is zero."""
        raise NotImplementedError

    def evaluate(self, lnr):
        """Array (n, len(lnr)) of B_j(ln r)."""
        raise NotImplementedError

    def group_index(self, group):
        return np.array([g == group for g in self.groups])


class LognormalBasis(SizeBasis):
    """Fixed lognormal volume modes, truncated at +-nsig and renormalized."""

    def __init__(self, rv_um, lnsigma, groups, nsig=3.0):
        self.rv = np.asarray(rv_um, float)
        self.lnsig = np.broadcast_to(np.asarray(lnsigma, float), self.rv.shape).copy()
        self.groups = tuple(groups)
        if len(self.groups) != self.rv.size:
            raise ValueError("one group label per function")
        self.nsig = float(nsig)
        self.names = tuple(f"ln{g[0]}{i}_rv{r:.3g}" for i, (g, r) in enumerate(zip(self.groups, self.rv)))
        # truncated-Gaussian normalization (exact)
        from math import erf, sqrt
        self._norm = np.full(self.rv.size, erf(self.nsig / sqrt(2.0)))

    def support_lnr(self):
        lo = np.log(self.rv) - self.nsig * self.lnsig
        hi = np.log(self.rv) + self.nsig * self.lnsig
        return float(lo.min()), float(hi.max())

    def evaluate(self, lnr):
        lnr = np.asarray(lnr, float)[None, :]
        mu = np.log(self.rv)[:, None]
        s = self.lnsig[:, None]
        z = (lnr - mu) / s
        b = np.exp(-0.5 * z ** 2) / (np.sqrt(2.0 * np.pi) * s * self._norm[:, None])
        b[np.abs(z) > self.nsig] = 0.0
        return b

    @classmethod
    def default(cls):
        """Starting configuration for PI-Neph behind the LARGE inlet (to be tuned
        in the synthetic closed loop): 6 fine functions 0.05-0.40 um and 3 coarse
        0.6-2.4 um (volume radii), neighbours overlapping at about 1 sigma."""
        fine = np.exp(np.linspace(np.log(0.05), np.log(0.40), 6))
        coarse = np.exp(np.linspace(np.log(0.6), np.log(2.4), 3))
        lnsig_f = 0.9 * np.diff(np.log(fine)).mean()
        lnsig_c = 0.9 * np.diff(np.log(coarse)).mean()
        return cls(np.r_[fine, coarse], np.r_[np.full(6, lnsig_f), np.full(3, lnsig_c)],
                   ["fine"] * 6 + ["coarse"] * 3)


class TriangleBinBasis(SizeBasis):
    """Hat functions in ln r on given nodes (GRASP-style bins); pair with a
    smoothness prior on the amplitudes. End functions are half hats."""

    def __init__(self, nodes_um, groups):
        self.nodes = np.asarray(nodes_um, float)
        self.lnn = np.log(self.nodes)
        self.groups = tuple(groups)
        if len(self.groups) != self.nodes.size:
            raise ValueError("one group label per node")
        self.names = tuple(f"bin{i}_r{r:.3g}" for i, r in enumerate(self.nodes))
        h = np.diff(self.lnn)
        self._area = np.r_[h[0] / 2, (h[:-1] + h[1:]) / 2, h[-1] / 2]

    def support_lnr(self):
        return float(self.lnn[0]), float(self.lnn[-1])

    def evaluate(self, lnr):
        lnr = np.asarray(lnr, float)
        eye = np.eye(self.nodes.size)
        out = np.array([np.interp(lnr, self.lnn, e, left=0.0, right=0.0) for e in eye])
        return out / self._area[:, None]

    @classmethod
    def default(cls, split_um=0.5):
        """16 nodes 0.05-2.9 um (ratio ~1.31), GRASP-like; 'fine' below split_um.
        Pair with a second-difference smoothness prior on ln V (PriorConfig)."""
        nodes = np.exp(np.linspace(np.log(0.05), np.log(2.9), 16))
        return cls(nodes, ["fine" if r < split_um else "coarse" for r in nodes])
