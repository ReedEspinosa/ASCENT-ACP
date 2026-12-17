"""Retrieval: global start by variable projection, then Levenberg-Marquardt
with Gaussian priors, Laplace posterior covariance.

Cost: phi(x) = (y - F(x))^T S^-1 (y - F(x)) + (x - xa)^T P (x - xa), where P
is the prior precision (diagonal terms plus spectral-smoothness differences).
S is fixed per cycle (built from measured quantities) and whitened once.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import nnls

from . import kernels as kn
from .instruments import ri_weights


@dataclass
class PriorConfig:
    lnV_mean: float = 0.0
    lnV_sigma: float = 6.0
    zns_mean: float = 0.0
    zns_sigma: float = 3.0
    mr_mean: float = 1.50
    mr_sigma: float = 0.15
    lnmi_mean: float = float(np.log(0.005))
    lnmi_sigma: float = 3.0
    lngain_sigma: float = 0.05
    smooth_mr_sigma: float = 0.03       # per adjacent channel pair
    smooth_lnmi_sigma: float = 0.5
    lnV_d2_sigma: float = None          # second-difference smoothness on ln V (bin bases)
    lngain_sigmas: dict = field(default_factory=dict)   # per channel override
    # --- prior v2 options (2026-12-11); all None/empty reproduces the v1 prior ---
    fns_prior: dict = field(default_factory=dict)       # group -> (mean, sigma) for shape="linear"
    mr_level: tuple = None              # (mean, sigma) on the channel-mean mr; replaces the per-channel mr prior
    lnV_shape: tuple = None             # (r_v [um], ln sigma_g): lognormal shape of the ln V prior mean
    lnV_sigma_coarse: float = None      # ln V sigma ramps from lnV_sigma (r <= 0.5 um) to this at the last node


@dataclass
class Bounds:
    mr: tuple = (1.30, 1.69)
    lnmi: tuple = (float(np.log(1e-5)), float(np.log(0.45)))
    lnV: tuple = (-20.0, 12.0)
    zns: tuple = (-8.0, 8.0)


def lnV_prior_mean(basis, cfg, v_total=1.0):
    """ln V per basis function for a lognormal volume shape with total v_total."""
    rv, ls = cfg.lnV_shape
    lnn = np.log(basis.nodes)
    w = np.exp(-0.5 * ((lnn - np.log(rv)) / ls) ** 2) * basis._area
    w = w / w.sum()
    return np.log(np.maximum(v_total * w, 1e-12))


def build_prior(layout, cfg=PriorConfig(), basis=None, v_total=1.0):
    """Prior mean and precision. basis / v_total are needed for cfg.lnV_shape (prior v2)."""
    n = layout.n
    xa = np.zeros(n)
    P = np.zeros((n, n))

    def diag(sl, mean, sigma):
        xa[sl] = mean
        idx = np.arange(n)[sl]
        P[idx, idx] += 1.0 / np.asarray(sigma, float) ** 2

    if cfg.lnV_shape is not None:
        sig = np.full(layout.s_lnV.stop - layout.s_lnV.start, cfg.lnV_sigma, float)
        if cfg.lnV_sigma_coarse is not None:
            lnn = np.log(basis.nodes)
            t = np.clip((lnn - np.log(0.5)) / (lnn[-1] - np.log(0.5)), 0.0, 1.0)
            sig = cfg.lnV_sigma + t * (cfg.lnV_sigma_coarse - cfg.lnV_sigma)
        diag(layout.s_lnV, lnV_prior_mean(basis, cfg, v_total), sig)
    else:
        diag(layout.s_lnV, cfg.lnV_mean, cfg.lnV_sigma)
    if layout.shape_linear:
        idx = np.arange(n)[layout.s_zns]
        for k, g in zip(idx, layout.group_names):
            m, s_ = cfg.fns_prior.get(g, (0.5, 1.0))
            xa[k] = m
            P[k, k] += 1.0 / s_ ** 2
    else:
        diag(layout.s_zns, cfg.zns_mean, cfg.zns_sigma)
    if cfg.mr_level is not None:
        idx = np.arange(n)[layout.s_mr]
        xa[idx] = cfg.mr_level[0]
        d = np.zeros(n)
        d[idx] = 1.0 / idx.size
        P += np.outer(d, d) / cfg.mr_level[1] ** 2
    else:
        diag(layout.s_mr, cfg.mr_mean, cfg.mr_sigma)
    diag(layout.s_lnmi, cfg.lnmi_mean, cfg.lnmi_sigma)
    if layout.fit_gain:
        for k, c in enumerate(layout.channels):
            i = layout.s_gain.start + k
            P[i, i] += 1.0 / cfg.lngain_sigmas.get(c, cfg.lngain_sigma) ** 2
    if cfg.lnV_d2_sigma:
        idx = np.arange(n)[layout.s_lnV]
        for a, b, c in zip(idx[:-2], idx[1:-1], idx[2:]):
            d = np.zeros(n)
            d[a], d[b], d[c] = 1.0, -2.0, 1.0
            P += np.outer(d, d) / cfg.lnV_d2_sigma ** 2
    for sl, sig in ((layout.s_mr, cfg.smooth_mr_sigma), (layout.s_lnmi, cfg.smooth_lnmi_sigma)):
        idx = np.arange(n)[sl]
        for a, b in zip(idx[:-1], idx[1:]):
            d = np.zeros(n)
            d[a], d[b] = 1.0, -1.0
            P += np.outer(d, d) / sig ** 2
    return xa, P


@dataclass
class Result:
    x: np.ndarray
    cov: np.ndarray
    cost: float
    chi2: float
    n_obs: int
    n_iter: int
    converged: bool
    J: np.ndarray = field(repr=False, default=None)
    shift: np.ndarray = field(repr=False, default=None)   # mean model-error correction subtracted from y

    @property
    def sigma(self):
        return np.sqrt(np.diag(self.cov))


def _clip(x, layout, bounds):
    x = x.copy()
    for sl, (lo, hi) in ((layout.s_mr, bounds.mr), (layout.s_lnmi, bounds.lnmi),
                         (layout.s_lnV, bounds.lnV),
                         (layout.s_zns, (0.0, 1.0) if layout.shape_linear else bounds.zns)):
        x[sl] = np.clip(x[sl], lo, hi)
    return x


def global_start(fm, y, S, mask, mr_nodes=range(2, 21, 2), mi_nodes=range(1, 14),
                 fns_grid=(0.1, 0.5, 0.9)):
    """Grid over spectrally flat (mr, mi) at kernel-table nodes (no
    interpolation) and a common non-spherical fraction, with a weighted NNLS
    for the volumes (X11 and X12 + D*X11 are linear in V)."""
    lay = fm.layout
    any_table = next(iter(fm.tables.values()))
    sig = np.sqrt(np.diag(S))
    full_sig = np.full(fm.ny, np.inf)
    full_sig[mask] = sig
    n_ph = sum(fm.n_obs_phase)
    na = len(fm.instrument.absorption)
    best = (np.inf, None)
    off = 0
    meas = []
    for ci, c in enumerate(fm.instrument.phase):
        k = fm.n_obs_phase[ci]
        sl_l = slice(off, off + k)
        sl_d = slice(n_ph + off, n_ph + off + k)
        meas.append((c.name, sl_l, sl_d))
        off += k
    for fns in fns_grid:
        f = np.full(len(lay.group_names), fns)
        for im in mr_nodes:
            for iu in mi_nodes:
                mr, mi = any_table.mr[im], kn.u_to_mi(any_table.u[iu])
                rows, rhs = [], []
                for (name, sl_l, sl_d) in meas:
                    t = fm.tables[name]
                    pos = fm._angle_pos[name]
                    k11 = fm._mix(t.t11[:, :, im, iu][..., pos], f)[0].T
                    k12 = fm._mix(t.t12[:, :, im, iu][..., pos], f)[0].T
                    m_l = mask[sl_l]
                    m_d = mask[sl_d] & m_l          # DoLP rows are scaled by the measured X11
                    x11m = np.exp(y[sl_l])
                    rows.append(k11[m_l] / (x11m[m_l] * full_sig[sl_l][m_l])[:, None])
                    rhs.append(1.0 / full_sig[sl_l][m_l])
                    dm = y[sl_d]
                    rows.append((k12[m_d] + dm[m_d][:, None] * k11[m_d])
                                / (x11m[m_d] * full_sig[sl_d][m_d])[:, None])
                    rhs.append(np.zeros(m_d.sum()))
                for si, a in enumerate(fm.instrument.scattering):
                    i = fm.s_sca.start + si
                    if not mask[i]:
                        continue
                    ks = fm._mix(fm.sca_tables[a.name].tsca[:, :, im, iu], f)[0]
                    rows.append((ks / (np.exp(y[i]) * full_sig[i]))[None, :])       # observed as ln b_sca
                    rhs.append(np.array([1.0 / full_sig[i]]))
                for ai, a in enumerate(fm.instrument.absorption):
                    i = fm.ny - na + ai
                    if not mask[i]:
                        continue
                    ka = fm.abs_tables[a.name].tabs_over_mi[:, :, im, iu] * mi
                    rows.append((fm._mix(ka, f)[0] / full_sig[i])[None, :])
                    rhs.append(np.array([y[i] / full_sig[i]]))
                A = np.vstack(rows)
                b = np.concatenate(rhs)
                v, rn = nnls(A, b)
                if rn < best[0]:
                    best = (rn, (v, mr, mi, fns))
    v, mr, mi, fns = best[1]
    vmax = v.max() if v.max() > 0 else 1.0
    lnV = np.log(np.maximum(v, 1e-3 * vmax))
    nc = len(lay.channels)
    x0 = lay.pack(lnV, np.full(len(lay.group_names), fns if lay.shape_linear else np.log(fns / (1 - fns))),
                  np.full(nc, mr), np.full(nc, np.log(mi)))
    return x0


def solve(fm, y, S, mask=None, prior=None, x0=None, bounds=Bounds(), maxiter=40, tol=1e-6):
    lay = fm.layout
    mask = np.ones(fm.ny, bool) if mask is None else np.asarray(mask, bool)
    xa, P = prior if prior is not None else build_prior(lay)
    L = np.linalg.cholesky(S)
    yw = solve_triangular(L, y[mask], lower=True)
    if x0 is None:
        x0 = global_start(fm, y, S, mask)
    x = _clip(x0, lay, bounds)

    def cost_parts(x):
        F, J = fm(x)
        rw = yw - solve_triangular(L, F[mask], lower=True)
        Jw = solve_triangular(L, J[mask], lower=True)
        dx = x - xa
        return rw @ rw + dx @ P @ dx, rw @ rw, rw, Jw

    phi, chi2, rw, Jw = cost_parts(x)
    lam = 1e-2
    converged = False
    it = 0
    for it in range(1, maxiter + 1):
        A = Jw.T @ Jw + P
        g = Jw.T @ rw - P @ (x - xa)
        accepted = False
        for _ in range(12):
            step = np.linalg.solve(A + lam * np.diag(np.diag(A)), g)
            xn = _clip(x + step, lay, bounds)
            phin, chi2n, rwn, Jwn = cost_parts(xn)
            if phin < phi:
                accepted = True
                break
            lam *= 5.0
        if not accepted:
            converged = True
            break
        rel = (phi - phin) / max(phi, 1e-12)
        x, phi, chi2, rw, Jw = xn, phin, chi2n, rwn, Jwn
        lam = max(lam / 3.0, 1e-6)
        if rel < tol:
            converged = True
            break
    cho = cho_factor(Jw.T @ Jw + P)
    cov = cho_solve(cho, np.eye(lay.n))
    return Result(x=x, cov=cov, cost=phi, chi2=chi2, n_obs=int(mask.sum()), n_iter=it,
                  converged=converged, J=Jw)


def solve_two_pass(fm, y, cov_model, mask=None, prior=None, npass=2, model_error=None, **cov_kwargs):
    """Retrieval with the covariance rebuilt from the model after pass 1.

    Pass 1 builds S from the (smoothed) measurement. Later passes build S from
    the fitted phase matrix (noise-free), keeping the measured b_abs for the
    PSAP terms and the modelled b_sca for the PSAP scattering artefact. In the
    synthetic closed loop, S from the noisy measurement biased mr by +0.02 to
    +0.08 and SPH(fine) by -0.1 to -0.4, because the low-rank templates take on
    the noise pattern. Two passes remove this (bias <= 0.006 in mr; spread ~ the
    Laplace sigma). Returns the final Result and the last S.

    model_error: optional callable x -> (mu, [(v, sigma), ...]) with full-length
    vectors, evaluated at the pass-1 state: a forward-model error with mean mu
    (subtracted from y) and covariance sum sigma^2 v v^T (added to S and to the
    systematic part), e.g. coatedbc.CoatedBC.terms. Result.shift holds mu.
    """
    na = len(fm.instrument.absorption)
    S = cov_model.build(fm, y, mask=mask, **cov_kwargs)
    res = solve(fm, y, S, mask=mask, prior=prior)
    for _ in range(npass - 1):
        ym = fm(res.x, jacobian=False)
        if na:
            ym[-na:] = y[-na:]
        p = fm.products(res.x)
        kw = dict(cov_kwargs)
        if na and "b_sca" not in kw:
            kw["b_sca"] = [sum(w * p[c]["b_sca"] for c, w in ri_weights(a)) for a in fm.instrument.absorption]
        try:
            S = cov_model.build(fm, ym, mask=mask, **kw)
        except TypeError:
            S = cov_model.build(fm, ym, mask=mask)
        y_fit, mu = y, None
        if model_error is not None:
            mu, cols = model_error(res.x)
            sel = np.ones(fm.ny, bool) if mask is None else np.asarray(mask, bool)
            add = sum(s ** 2 * np.outer(v[sel], v[sel]) for v, s in cols)
            S = S + add
            last = getattr(cov_model, "last", None)
            if last and "systematic" in last:
                last["systematic"] = last["systematic"] + add
            y_fit = y - mu
        res = solve(fm, y_fit, S, mask=mask, prior=prior, x0=res.x)
        res.shift = mu
    return res, S


def split_covariance(res, S, S_parts):
    """Posterior covariance contributed by each part of S (e.g. random / systematic).

    With the whitened Jacobian Jw = L^-1 J (S = L L^T) and posterior C, the
    linearized estimator responds to a data error e as dx = C Jw^T L^-1 e, so
    part P of S contributes C Jw^T (L^-1 P L^-T) Jw C. The remainder of C is the
    prior's contribution.
    """
    L = np.linalg.cholesky(S)
    K = res.cov @ res.J.T
    out = {}
    for name, Sp in S_parts.items():
        A = solve_triangular(L, solve_triangular(L, Sp, lower=True).T, lower=True)
        out[name] = K @ A @ K.T
    return out


def information(layout, res, prior):
    """How much of the solution comes from the data rather than the prior.

    With prior covariance Ca = P^-1 and posterior C, the averaging kernel is
    A = I - C P: the linearized response of the retrieved state to a change of
    the true state, x_hat - xa = A (x_true - xa).
    - sigma_prior: marginal prior sigma per state element (sqrt diag Ca). The
      information fraction of any scalar product f = g.x is
      1 - (g C g)/(g Ca g), which equals the response of f to a change of the
      truth distributed as the prior expects (along Ca g). It credits the data
      at the other wavelengths through the spectral-smoothness priors.
    - ak_diag: diag(A), the response of an element to a change of the truth in
      that element alone. Small for an element that is carried by a smoothness
      prior from its neighbours (e.g. ln mi at a wavelength without absorption
      data), even when its information fraction is high.
    - mr_level_ak: response of each channel's mr to a spectrally uniform change
      of the true mr (what the mr level prior pulls on); use it to undo or
      weight the prior pull when averaging cycles.
    - dfs: trace(A), degrees of freedom for signal.
    """
    xa, P = prior
    Ca = np.linalg.inv(P)
    A = np.eye(layout.n) - res.cov @ P
    e = np.zeros(layout.n)
    e[layout.s_mr] = 1.0
    return dict(Ca=Ca, sigma_prior=np.sqrt(np.diag(Ca)), ak_diag=np.diag(A).copy(),
                mr_level_ak=(A @ e)[layout.s_mr], dfs=float(np.trace(A)))


def propagate(fm, res, h=1e-5, covs=None):
    """Linearized uncertainty of derived products (SSA, b_abs, volumes, SPH).
    covs: optional dict name -> state covariance; adds '<name>' sigmas."""
    def flat(p):
        keys, vals = [], []
        for c in fm.layout.channels:
            for k in ("ssa", "b_sca", "b_abs"):
                keys.append(f"{k}:{c}")
                vals.append(p[c][k])
        for g, v in p["volume"].items():
            keys.append(f"V:{g}")
            vals.append(v)
        for g, v in p["sph"].items():
            keys.append(f"sph:{g}")
            vals.append(v)
        for g, v in p["reff"].items():
            keys.append(f"reff:{g}")
            vals.append(v)
        return keys, np.array(vals)

    keys, f0 = flat(fm.products(res.x))
    G = np.zeros((f0.size, res.x.size))
    for k in range(res.x.size):
        e = np.zeros_like(res.x)
        e[k] = h
        G[:, k] = (flat(fm.products(res.x + e))[1] - flat(fm.products(res.x - e))[1]) / (2 * h)
    cov = G @ res.cov @ G.T
    out = dict(zip(keys, zip(f0, np.sqrt(np.diag(cov)))))
    if covs:
        for name, C in covs.items():
            sd = np.sqrt(np.maximum(np.diag(G @ C @ G.T), 0.0))
            for k, v in zip(keys, sd):
                out[f"{name}:{k}"] = v
    return out

