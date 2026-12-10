"""Measurement-error covariance.

Stage 1 (this module, placeholder): per channel and observable,
    S = s_white^2 I + s_ar1^2 R_AR1(ell) + s_common^2 11^T,
plus a PSAP block (relative + floor, correlated across wavelength). The
physical model of ERROR_MODEL.md (emulator templates per error source) will
replace build() behind the same interface: S for the masked observation
vector of one cycle, from measured quantities.
"""
from dataclasses import dataclass, field

import numpy as np


def ar1_corr(angles_deg, ell_deg):
    a = np.asarray(angles_deg, float)
    return np.exp(-np.abs(a[:, None] - a[None, :]) / ell_deg)


@dataclass
class ChannelErrors:
    lnf_white: float
    lnf_ar1: float
    lnf_common: float
    dolp_white: float
    dolp_ar1: float
    dolp_common: float
    ell_deg: float = 8.0


# Starting values: SEAC4RS per-sample scatter (A.14 C4) and the 2019 JGR
# budgets (532: 6% / 0.06; 473 and 671: 20% / 0.09).
STAGE1_SEAC4RS = {
    "b473": ChannelErrors(0.02, 0.06, 0.18, 0.02, 0.07, 0.03),
    "g532": ChannelErrors(0.015, 0.03, 0.05, 0.015, 0.045, 0.02),
    "r671": ChannelErrors(0.02, 0.06, 0.18, 0.02, 0.07, 0.03),
}


@dataclass
class Stage1Covariance:
    channels: dict = field(default_factory=lambda: dict(STAGE1_SEAC4RS))
    abs_rel: float = 0.20
    abs_floor: float = 0.5            # Mm^-1 at the averaging time
    abs_corr: float = 0.9             # correlation of the relative part across wavelength
    include_common: bool = True       # set False when lngain is a state element

    def build(self, fm, y_meas, mask=None):
        """Covariance of the full observation vector (then masked)."""
        blocks_l, blocks_d = [], []
        for c in fm.instrument.phase:
            e = self.channels[c.name]
            a = c.angles_deg
            r = ar1_corr(a, e.ell_deg)
            one = np.ones((a.size, a.size)) if self.include_common else 0.0
            blocks_l.append(e.lnf_white ** 2 * np.eye(a.size) + e.lnf_ar1 ** 2 * r
                            + e.lnf_common ** 2 * one)
            blocks_d.append(e.dolp_white ** 2 * np.eye(a.size) + e.dolp_ar1 ** 2 * r
                            + e.dolp_common ** 2 * one)
        na = len(fm.instrument.absorption)
        babs = np.asarray(y_meas[fm.ny - na:], float) if na else np.zeros(0)
        rel = self.abs_rel * np.abs(babs)
        corr = np.full((na, na), self.abs_corr)
        np.fill_diagonal(corr, 1.0)
        sa = np.outer(rel, rel) * corr + self.abs_floor ** 2 * np.eye(na)
        S = _block_diag(blocks_l + blocks_d + [sa])
        if mask is not None:
            S = S[np.ix_(mask, mask)]
        return S


def _block_diag(blocks):
    n = sum(b.shape[0] for b in blocks)
    out = np.zeros((n, n))
    i = 0
    for b in blocks:
        k = b.shape[0]
        out[i:i + k, i:i + k] = b
        i += k
    return out
