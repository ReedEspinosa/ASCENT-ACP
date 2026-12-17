"""Dry, wet and ambient states from the retrieved chamber-RH state (ERROR_MODEL.md Sect. 6.1g).

The retrieval describes the aerosol as it sits in the PI-Neph chamber, at the chamber RH. This
module is a post-processing step on the per-flight retrieval files: it never changes the retrieval.

Model (one kappa per cycle, no Kelvin term, metastable branch):
    volume growth from dry (RH = 0):   G(RH) = 1 + kappa * a / (1 - a),  a = RH / 100
    radius ratio between two states:   g = [G(RH_to) / G(RH_from)]^(1/3)
- Only the spherical volume fraction takes up water; the non-spherical fraction of each size
  group keeps its size and refractive index.
- The spherical particles keep their identity: every size bin moves by the same factor g and
  its volume grows by g^3. Nothing is re-binned: a kernel at radius r*g and wavelength lam equals
  the kernel at radius r and wavelength lam/g, so the grown state is evaluated exactly on the
  retrieval's own size basis.
- Refractive index by volume mixing with water: m = m_w + (m_chamber - m_w) / g^3 (real part;
  the imaginary part is diluted the same way and is used only for the scattering calculation).
- Absorption is assumed unchanged by water uptake: b_abs of every state is the retrieved one
  (the PSAP samples dry; the retrieval ties the chamber-state absorption to it).

kappa comes from the LARGE f(RH) product (fRH550_RH20to80: TSI 550 nm scattering at 80% over 20%):
the modelled ratio of TSI scattering (7-170 deg, 550 nm, refractive index interpolated between the
532 and 671 nm channels) of the retrieved state grown from the chamber RH to 80% and to 20%, behind
the nephelometer size cut, is matched to the measurement. This is the objective of ISARA's
kappa_fit='ratio'; no ISARA output is used. kappa is allowed down to KAPPA_MIN (not truncated at 0).

States: 'dry' = 20% RH (the f(RH) reference), 'wet' = 80% RH, 'ambient' = the aircraft RH.

Two sources of the water content (--water):
  frh            the constant kappa above, fitted to the LARGE f(RH) (the only source up to 0.3.x).
  dash (default) kappa from the DASH-SP growth factors, with the RH dependence of sulfate solutions
                 (water.py): G(RH) = 1 + kappa_80 * S(RH) * a / (1 - a). The LARGE f(RH) is then not used;
                 the f(RH) this state implies is stored next to the measured one.

python -m polara.humidify <run_dir> [--water frh|dash] [--workers N]
    -> writes <run_dir>/hum_seac4rs_<day>.npz (frh) or <run_dir>/hum_dash_seac4rs_<day>.npz (dash)
"""
import argparse
import os
import sys
from dataclasses import dataclass
from functools import partial
from math import erfc, sqrt
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # one BLAS thread per process (see run.py); before numpy loads

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from . import ingest, kernels as kn, sampling, water as wt  # noqa: E402

DRY_RH, WET_RH = 20.0, 80.0
KAPPA_MIN, KAPPA_MAX = -0.10, 1.5
AMBIENT_RH_MAX = 96.0            # ASCENT rule: 1 Hz ambient RH is used only where 0 < RH <= 96, never capped
SIGMA_RH_CHAMBER = 3.0           # % RH, 1 sigma of the chamber RH sensor (assumed)
SIGMA_F_REL = 0.05               # relative 1 sigma of the f(RH) measurement, on top of its scatter in the cycle
KAPPA_DEFAULT = (0.10, 0.08)     # (kappa, 1 sigma) for a cycle without f(RH) in a flight with too few fitted cycles
MIN_FLIGHT_KAPPA = 10            # (SEAC4RS campaign median and spread of the fitted kappa)
TSI_ANGLES = np.arange(7.0, 171.0)
LAM_TSI = 0.550
_WATER = (np.array([0.450, 0.475, 0.500, 0.525, 0.550, 0.575, 0.600, 0.625, 0.650, 0.675, 0.700]),
          np.array([1.337, 1.336, 1.335, 1.334, 1.333, 1.333, 1.332, 1.332, 1.331, 1.331, 1.331]))
STATES = ("dry", "wet", "ambient")
HUM_PREFIX = {"frh": "hum_", "dash": "hum_dash_"}      # output file prefix per water source
WATER_DEFAULT = "dash"           # since 0.4.0; "frh" reproduces 0.3.x


def n_water(lam_um):
    """Real refractive index of water (Hale and Querry 1973, 25 C)."""
    return float(np.interp(lam_um, *_WATER))


def gf3(kappa, rh, shape=None):
    """Volume growth from dry. shape: None for a constant kappa, or S(RH) with kappa(RH) = kappa * S(RH)."""
    a = np.clip(rh, 0.0, 99.0) / 100.0
    if shape is not None:
        kappa = kappa * shape(100.0 * a)
    return 1.0 + kappa * a / (1.0 - a)


def growth(kappa, rh_from, rh_to, shape=None):
    """Radius ratio of a spherical particle between two RH states."""
    return (gf3(kappa, rh_to, shape) / gf3(kappa, rh_from, shape)) ** (1.0 / 3.0)


@dataclass(frozen=True)
class SizeCut:
    """Impactor ahead of the nephelometers: lognormal transmission curve on the geometric diameter.
    Default: the LARGE submicron cut as ISARA V9 models it (D50 1.0 um aerodynamic, gsd 1.15,
    particle density 1.77 g cm^-3 for the aerodynamic-to-geometric conversion)."""
    d50_aero_um: float = 1.0
    gsd: float = 1.15
    density: float = 1.77

    def transmission(self, r_um):
        d50 = self.d50_aero_um / sqrt(self.density)
        z = np.log(2.0 * np.asarray(r_um, float) / d50) / (sqrt(2.0) * np.log(self.gsd))
        return 0.5 * np.vectorize(erfc)(z)


class Humidifier:
    def __init__(self, fm, cut=SizeCut(), kernel_path=kn.KERNEL_V5, lng_range=(-0.45, 1.30), lng_step=0.01,
                 dry_rh=DRY_RH, wet_rh=WET_RH, sigma_rh=SIGMA_RH_CHAMBER):
        """dry_rh, wet_rh: RH [%] of the states 'dry' and 'wet'; sigma_rh: 1 sigma of the chamber RH [%]."""
        self.fm = fm
        self.dry_rh, self.wet_rh, self.sigma_rh = dry_rh, wet_rh, sigma_rh
        self.cut = cut
        lay = fm.layout
        self.chan = [(c.name, c.wavelength_um) for c in fm.instrument.phase]
        kf = kn.KernelFile(kernel_path, shapes=(0, 1), angles_deg=TSI_ANGLES)
        th = np.deg2rad(TSI_ANGLES)
        self._k_sca = kf.k_sca                                             # (shape, mr, mi, x)
        self._k_tsi = 0.5 * np.trapezoid(kf.k11 * np.sin(th), th, axis=-1)   # TSI-truncated scattering
        self._mr, self._u = kf.mr, kf.u
        # basis weights on a grid of ln g (size shift), per wavelength: linear in between
        self._lng = np.arange(lng_range[0], lng_range[1] + 1e-9, lng_step)
        self._w = {}
        for lam in [w for _, w in self.chan] + [LAM_TSI]:
            self._w[lam] = np.array([kf.basis_weights(lam / np.exp(s), fm.basis, nfine=2000)
                                     for s in self._lng]) * (kn.LAMBDA0_UM / lam)   # per unit grown volume
        self._gidx = fm._gidx
        self._fine = np.array([g == "fine" for g in fm.basis.groups])
        # hat functions on a fine grid, for the bin-mean impactor transmission
        lo, hi = fm.basis.support_lnr()
        self._lnr = np.linspace(lo, hi, 3000)
        self._hat = fm.basis.evaluate(self._lnr)
        i5 = lay.channels.index("g532")           # the two channels around 550 nm
        i6 = i5 + 1
        self._i550 = (i5, i6, (LAM_TSI - self.chan[i5][1]) / (self.chan[i6][1] - self.chan[i5][1]))

    # -- kernels ---------------------------------------------------------------------------------
    def _weights(self, lam, g):
        s = np.log(g)
        if not (self._lng[0] <= s <= self._lng[-1]):
            raise ValueError(f"growth factor {g:.3f} outside the tabulated range")
        t = (s - self._lng[0]) / (self._lng[1] - self._lng[0])
        i = min(int(t), self._lng.size - 2)
        return (1.0 - (t - i)) * self._w[lam][i] + (t - i) * self._w[lam][i + 1]

    def _ri(self, table, mr, mi):
        """(mr, mi, x) table -> (x,) at one refractive index (same interpolation as the retrieval)."""
        wm, dwm = kn._hermite_weights(self._mr, mr)
        wu, dwu = kn._hermite_weights(self._u, float(kn.mi_to_u(max(mi, 0.0))))
        sm, wm, _ = kn._stencil(wm, dwm)
        su, wu, _ = kn._stencil(wu, dwu)
        return np.einsum("m,n,mnx->x", wm, wu, table[sm, su])

    def _per_volume(self, tables, lam, mr, mi, g, n_w):
        """Per unit volume of each basis function: (grown spherical part at the wet index, per grown
        volume; non-spherical part at the chamber index)."""
        g3 = g ** 3
        sph = self._weights(lam, g) @ self._ri(tables[0], n_w + (mr - n_w) / g3, mi / g3)
        nsp = self._weights(lam, 1.0) @ self._ri(tables[1], mr, mi)
        return sph, nsp

    def transmission(self, g):
        """Bin-mean impactor transmission for particles of radius r * g."""
        if self.cut is None:
            return np.ones(self._hat.shape[0])
        return np.trapezoid(self._hat * self.cut.transmission(np.exp(self._lnr) * g)[None, :], self._lnr, axis=-1)

    # -- state ------------------------------------------------------------------------------------
    def unpack(self, x):
        lay = self.fm.layout
        x = np.asarray(x, float)
        fns, _ = self.fm.shape_fraction(x)
        return np.exp(x[lay.s_lnV]), fns[self._gidx], x[lay.s_mr], np.exp(x[lay.s_lnmi])

    def scattering(self, x, g):
        """b_sca [Mm^-1] at the phase-channel wavelengths for the spherical fraction grown by g."""
        V, f, mr, mi = self.unpack(x)
        out = []
        for ci, (_, lam) in enumerate(self.chan):
            sph, nsp = self._per_volume(self._k_sca, lam, mr[ci], mi[ci], g, n_water(lam))
            out.append(np.sum((1 - f) * V * g ** 3 * sph + f * V * nsp))
        return np.array(out)

    def tsi_scattering(self, x, g, g_cut, cut=True):
        """Modelled TSI 550 nm scattering (7-170 deg) of the state grown by g, behind the size cut
        applied to the particles as they are at growth g_cut (the dry line)."""
        V, f, mr, mi = self.unpack(x)
        i5, i6, t = self._i550
        mr550 = mr[i5] + t * (mr[i6] - mr[i5])
        mi550 = float(np.exp(np.log(mi[i5]) + t * (np.log(mi[i6]) - np.log(mi[i5]))))
        sph, nsp = self._per_volume(self._k_tsi, LAM_TSI, mr550, mi550, g, n_water(LAM_TSI))
        ts = self.transmission(g_cut) if cut else 1.0
        tn = self.transmission(1.0) if cut else 1.0
        return float(np.sum(ts * (1 - f) * V * g ** 3 * sph + tn * f * V * nsp))

    def f_model(self, x, kappa, rh_chamber, cut=True, shape=None):
        g20, g80 = growth(kappa, rh_chamber, self.dry_rh, shape), growth(kappa, rh_chamber, self.wet_rh, shape)
        return self.tsi_scattering(x, g80, g20, cut) / self.tsi_scattering(x, g20, g20, cut)

    def fit_kappa(self, x, rh_chamber, f_meas, cut=True):
        """(kappa, source): source 'frh', 'frh_low' / 'frh_high' (measurement outside the model range,
        kappa at the bound) or 'none' (no valid f(RH))."""
        if not (np.isfinite(f_meas) and np.isfinite(rh_chamber) and f_meas > 0):
            return np.nan, "none"
        lo, hi = self.f_model(x, KAPPA_MIN, rh_chamber, cut), self.f_model(x, KAPPA_MAX, rh_chamber, cut)
        if f_meas <= lo:
            return KAPPA_MIN, "frh_low"
        if f_meas >= hi:
            return KAPPA_MAX, "frh_high"
        return brentq(lambda k: self.f_model(x, k, rh_chamber, cut) - f_meas, KAPPA_MIN, KAPPA_MAX, xtol=1e-5), "frh"

    def state(self, x, kappa, rh_chamber, rh_to, shape=None):
        """Products of the state at rh_to: b_sca (per channel), mr and mi of the hygroscopic (spherical)
        particles per channel (volume mixing with water, whose mi is taken as zero), fine and coarse
        volume, and the radius growth factor from the chamber."""
        V, f, mr, mi = self.unpack(x)
        g = growth(kappa, rh_chamber, rh_to, shape)
        vol = V * ((1 - f) * g ** 3 + f)
        return dict(g=g, b_sca=self.scattering(x, g),
                    mr=np.array([n_water(lam) + (mr[ci] - n_water(lam)) / g ** 3 for ci, (_, lam) in enumerate(self.chan)]),
                    mi=mi / g ** 3, V_fine=float(vol[self._fine].sum()), V_coarse=float(vol[~self._fine].sum()))

    # -- one cycle ----------------------------------------------------------------------------------
    def cycle(self, x, rh_chamber, f_meas, sig_f, rh_ambient, base, kappa_default=None, anchor=None):
        """All humidified products of one cycle with uncertainties.

        kappa_default: (kappa, sigma) used when the cycle has no valid f(RH) (source 'default').
        anchor: (kappa at 80% per shape of water.SHAPES, sigma, source, rows) from water.DashAnchor. When
        given, f(RH) is not fitted: the central shape gives the state and half the difference between
        the two end shapes is added to the uncertainty.

        base: dict of the retrieved chamber-state products and their 1-sigma: b_sca, sig_b_sca, b_abs,
        ssa, sig_ssa, mr, sig_mr, sig_lnmi (arrays per channel), V_fine, sig_V_fine, V_coarse,
        sig_V_coarse. The uncertainty of a state is the retrieval uncertainty carried through the
        transformation (same relative uncertainty for b_sca, volume and mi; ssa through b_abs / b_sca;
        mr / g^3), plus in quadrature the effect of sigma(f) (through kappa) and of the chamber-RH
        uncertainty. The uncertainty of mi is in ln mi, as in the retrieval.
        """
        out = dict(kappa=np.nan, sig_kappa=np.nan, kappa_source="none", kappa_nocut=np.nan, f_meas=f_meas,
                   f_chamber=np.nan)
        nan3 = np.full(len(self.chan), np.nan)
        for s in STATES:
            out.update({f"b_sca_{s}": nan3, f"sig_b_sca_{s}": nan3, f"ssa_{s}": nan3, f"sig_ssa_{s}": nan3,
                        f"mr_{s}": nan3, f"sig_mr_{s}": nan3, f"mi_{s}": nan3, f"sig_lnmi_{s}": nan3,
                        f"V_fine_{s}": np.nan, f"sig_V_fine_{s}": np.nan,
                        f"V_coarse_{s}": np.nan, f"sig_V_coarse_{s}": np.nan, f"gf_{s}": np.nan})
        out["water_flag"] = -1
        dk, dr = 0.01, 1.0
        shape, ends = None, ()
        if anchor is not None:
            # DASH-SP kappa at 80% with a sulfate shape: no dependence on f(RH) or on the retrieved state
            k_s, sig_f, src, out["dash_rows"] = anchor
            if not np.isfinite(rh_chamber):
                src = "none"
            k_s = np.clip(k_s, KAPPA_MIN, KAPPA_MAX)
            kappa, shape = float(k_s[1]), wt.SHAPES[1]
            ends = ((float(k_s[0]), wt.SHAPES[0]), (float(k_s[2]), wt.SHAPES[2]))
            kp, km = min(kappa + dk, KAPPA_MAX), max(kappa - dk, KAPPA_MIN)
            dkdf, dkdr = 1.0, 0.0
            out.update(sig_kappa=sig_f if src != "none" else np.nan, kappa_chamber=np.nan, f_implied=np.nan)
            if src != "none":
                out["kappa_chamber"] = kappa * float(shape(rh_chamber))
                out["f_implied"] = self.f_model(x, kappa, rh_chamber, shape=shape)
        else:
            kappa, src = self.fit_kappa(x, rh_chamber, f_meas)
        if src == "none" and kappa_default is not None and np.isfinite(rh_chamber):
            # no f(RH) in this cycle: a typical kappa with its spread; no dependence on f or on the fit
            kappa, src = float(np.clip(kappa_default[0], KAPPA_MIN, KAPPA_MAX)), "default"
            kp, km = min(kappa + dk, KAPPA_MAX), max(kappa - dk, KAPPA_MIN)
            dkdf, sig_f, dkdr = 1.0, float(kappa_default[1]), 0.0      # sigma(kappa) enters in place of dkdf * sig_f
            out["sig_kappa"] = sig_f
        out["kappa_source"] = src
        if src == "none":
            return out
        out["kappa"] = kappa
        if src != "default" and anchor is None:
            out["kappa_nocut"] = self.fit_kappa(x, rh_chamber, f_meas, cut=False)[0]
            # sensitivity of kappa to f and to the chamber RH (implicit differentiation of the fit)
            kp, km = min(kappa + dk, KAPPA_MAX), max(kappa - dk, KAPPA_MIN)
            dfdk = (self.f_model(x, kp, rh_chamber) - self.f_model(x, km, rh_chamber)) / (kp - km)
            dfdr = (self.f_model(x, kappa, rh_chamber + dr) - self.f_model(x, kappa, rh_chamber - dr)) / (2 * dr)
            dkdf = 1.0 / dfdk if dfdk > 0 else np.nan
            dkdr = -dfdr * dkdf
            out["sig_kappa"] = float(np.hypot(dkdf * sig_f, dkdr * self.sigma_rh))
        targets = {"dry": self.dry_rh, "wet": self.wet_rh, "ambient": rh_ambient}

        def flat(p):
            return np.r_[p["b_sca"], p["mr"], p["V_fine"], p["V_coarse"], np.log(p["mi"])]

        nc = len(self.chan)
        for s, rh_to in targets.items():
            if not np.isfinite(rh_to):
                continue
            p0 = self.state(x, kappa, rh_chamber, rh_to, shape)
            dP_dk = (flat(self.state(x, kp, rh_chamber, rh_to, shape))
                     - flat(self.state(x, km, rh_chamber, rh_to, shape))) / (kp - km)
            dP_dr = (flat(self.state(x, kappa, rh_chamber + dr, rh_to, shape))
                     - flat(self.state(x, kappa, rh_chamber - dr, rh_to, shape))) / (2 * dr)
            # sigma(f) acts through kappa; sigma(RH_chamber) acts directly and through kappa
            hum = np.hypot(dP_dk * dkdf * sig_f, (dP_dr + dP_dk * dkdr) * self.sigma_rh)
            if ends:        # unknown salt: half the difference between the two end shapes
                lo_, hi_ = (flat(self.state(x, k, rh_chamber, rh_to, s_)) for k, s_ in ends)
                hum = np.hypot(hum, 0.5 * np.abs(hi_ - lo_))
            g3 = p0["g"] ** 3
            ret = np.r_[p0["b_sca"] * base["sig_b_sca"] / base["b_sca"], base["sig_mr"] / g3,
                        p0["V_fine"] * base["sig_V_fine"] / base["V_fine"],
                        p0["V_coarse"] * base["sig_V_coarse"] / base["V_coarse"], base["sig_lnmi"]]
            tot = np.hypot(ret, hum)
            ssa = p0["b_sca"] / (p0["b_sca"] + base["b_abs"])
            with np.errstate(divide="ignore", invalid="ignore"):
                sig_ssa_ret = base["sig_ssa"] * ssa * (1 - ssa) / (base["ssa"] * (1 - base["ssa"]))
            sig_ssa = np.hypot(sig_ssa_ret, ssa * (1 - ssa) * hum[:nc] / p0["b_sca"])
            out.update({f"b_sca_{s}": p0["b_sca"], f"sig_b_sca_{s}": tot[:nc], f"ssa_{s}": ssa, f"sig_ssa_{s}": sig_ssa,
                        f"mr_{s}": p0["mr"], f"sig_mr_{s}": tot[nc:2 * nc], f"V_fine_{s}": p0["V_fine"],
                        f"sig_V_fine_{s}": tot[2 * nc], f"V_coarse_{s}": p0["V_coarse"],
                        f"sig_V_coarse_{s}": tot[2 * nc + 1], f"gf_{s}": p0["g"],
                        f"mi_{s}": p0["mi"], f"sig_lnmi_{s}": tot[2 * nc + 2:]})
        # modelled f at the chamber RH relative to dry, and the flag: water correction beyond the retrieval sigma
        i5 = self.fm.layout.channels.index("g532")
        out["f_chamber"] = float(base["b_sca"][i5] / out["b_sca_dry"][i5])
        out["water_flag"] = int(abs(out["b_sca_dry"][i5] - base["b_sca"][i5]) > base["sig_b_sca"][i5]
                                or abs(out["mr_dry"][i5] - base["mr"][i5]) > base["sig_mr"][i5])
        return out


# -- inputs per cycle -------------------------------------------------------------------------------
def read_ambient_rh(day, base=ingest.SEAC4RS_DIR):
    """(t, RH over liquid water [%]) from the DC-8 housekeeping file; values outside (0, 96] are NaN."""
    c, d, _ = ingest.read_ict(ingest._one(base / f"SEAC4RS-DC8HSKPING_DC8_{day}_*.ict"))
    rh = d[:, c.index("Relative_Humidity_H2O")].copy()
    rh[~((rh > 0) & (rh <= AMBIENT_RH_MAX))] = np.nan
    return d[:, 0], rh


def _valid_mean(t, x, a, b, min_frac=0.3):
    sel = (t >= a) & (t < b)
    ok = sel & np.isfinite(x)
    if sel.sum() == 0 or ok.sum() < max(3, min_frac * sel.sum()):
        return np.nan, np.nan, 0
    return float(np.mean(x[ok])), float(np.std(x[ok])), int(ok.sum())


def aux_inputs(day, t_start, t_end, lag, base=ingest.SEAC4RS_DIR):
    """Per cycle: f(RH) (mean, 1 sigma) and ambient RH, over the air that is in the chamber during
    the cycle: the cycle span in LARGE time (t + lag), extended back by the chamber exchange time."""
    opt = ingest.read_large_optical(day, base)
    t = opt["UTC_mid"]
    f = opt["fRH550_RH20to80"].copy()
    f[~(f > 0)] = np.nan
    try:
        t_rh, rh = read_ambient_rh(day, base)
    except FileNotFoundError:
        t_rh, rh = np.array([0.0]), np.array([np.nan])
    n = len(t_start)
    fm_, fs_, ra_ = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        a, b = t_start[i] + lag[i] - sampling.TAU_CH, t_end[i] + lag[i]
        m, sd, k = _valid_mean(t, f, a, b)
        fm_[i] = m
        if k:
            n_eff = max(1.0, (b - a) / sampling.TAU_CH)
            fs_[i] = float(np.hypot(SIGMA_F_REL * m, sd / np.sqrt(n_eff)))
        ra_[i] = _valid_mean(t_rh, rh, a, b)[0]
    return fm_, fs_, ra_


def process_file(path, hum=None, fm=None, water=WATER_DEFAULT):
    from . import forward, instruments, run as _run
    z = np.load(path, allow_pickle=True)
    if "t_start" not in z.files or z["x"].ndim < 2:
        return None
    day = Path(path).stem.split("_")[1]
    if hum is None:
        fm = fm or forward.ForwardModel(instruments.PINEPH2_SEAC4RS, _run.BASIS(), shape=_run.SHAPE)
        hum = Humidifier(fm)
    lay = hum.fm.layout
    ch = lay.channels
    n = z["t_start"].size
    if "lag" in z.files:
        lag = z["lag"]
    else:                                   # runs before v9 did not store the lag
        pin = ingest.read_pineph_seac4rs(day)
        opt = ingest.read_large_optical(day)
        tsi = sampling.chamber_filter(opt["UTC_mid"], opt["Sc550_total"] * ingest.PI_NEPH_PER_LARGE)
        lag = np.full(n, sampling.find_lag(pin[532], opt["UTC_mid"], tsi)[0])
    f_meas, sig_f, rh_amb = aux_inputs(day, z["t_start"], z["t_end"], lag)
    anchors = [None] * n
    if water == "dash":
        dash_rows = wt.read_dash(day)
        none = (np.full(len(wt.SHAPES), np.nan), np.nan, "none", 0)
        src = wt.DashAnchor(dash_rows) if dash_rows is not None else None
        anchors = [src.at(z["t_start"][i] + lag[i] - sampling.TAU_CH, z["t_end"][i] + lag[i]) if src else none
                   for i in range(n)]
    imr = [lay.index[f"mr:{c}"] for c in ch]
    imi = [lay.index[f"lnmi:{c}"] for c in ch]
    rows, bases = [], []
    for i in range(n):
        base = dict(b_sca=np.array([z[f"b_sca:{c}"][i] for c in ch]), sig_b_sca=np.array([z[f"sig_b_sca:{c}"][i] for c in ch]),
                    b_abs=np.array([z[f"b_abs:{c}"][i] for c in ch]), ssa=np.array([z[f"ssa:{c}"][i] for c in ch]),
                    sig_ssa=np.array([z[f"sig_ssa:{c}"][i] for c in ch]), mr=z["x"][i, imr], sig_mr=z["sigma"][i, imr],
                    sig_lnmi=z["sigma"][i, imi],
                    V_fine=z["V:fine"][i], sig_V_fine=z["sig_V:fine"][i], V_coarse=z["V:coarse"][i],
                    sig_V_coarse=z["sig_V:coarse"][i])
        bases.append(base)
        try:
            rows.append(hum.cycle(z["x"][i], float(z["RH"][i]), f_meas[i], sig_f[i], rh_amb[i], base, anchor=anchors[i]))
        except Exception as e:          # noqa: BLE001 - keep the batch going, mark the cycle
            r = hum.cycle(z["x"][i], float(z["RH"][i]), np.nan, np.nan, np.nan, base,
                          anchor=None if water == "frh" else (np.full(len(wt.SHAPES), np.nan), np.nan, "none", 0))
            r["kappa_source"] = "error:" + type(e).__name__
            rows.append(r)
    # cycles without f(RH): the flight's median fitted kappa (the campaign default if the flight has
    # fewer than MIN_FLIGHT_KAPPA fitted cycles), with the flight's spread and no less than KAPPA_DEFAULT[1]
    fitted = np.array([r["kappa"] for r in rows if r["kappa_source"] == "frh"])
    kd = ((float(np.median(fitted)), float(max(np.std(fitted), KAPPA_DEFAULT[1])))
          if fitted.size >= MIN_FLIGHT_KAPPA else KAPPA_DEFAULT)
    for i, r in enumerate(rows):
        if water == "frh" and r["kappa_source"] == "none":
            try:
                rows[i] = hum.cycle(z["x"][i], float(z["RH"][i]), np.nan, np.nan, rh_amb[i], bases[i], kappa_default=kd)
            except Exception as e:      # noqa: BLE001
                r["kappa_source"] = "error:" + type(e).__name__
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]} if rows else {}
    out.update(t_start=z["t_start"], rh_chamber=z["RH"], rh_ambient=rh_amb, sig_f_meas=sig_f,
               channels=np.array(ch), dry_rh=DRY_RH, wet_rh=WET_RH)
    if water != "frh":
        out["water"] = water
    dst = Path(path).with_name(HUM_PREFIX[water] + Path(path).name)
    np.savez_compressed(dst, **out)
    return dst, n


_HUM = {}


def _worker_init():
    from . import forward, instruments, run as _run
    fm = forward.ForwardModel(instruments.PINEPH2_SEAC4RS, _run.BASIS(), shape=_run.SHAPE)
    _HUM["h"] = Humidifier(fm)


def _worker(path, water=WATER_DEFAULT):
    r = process_file(path, _HUM["h"], water=water)
    return f"{Path(path).name}: {r[1]} cycles -> {r[0].name}" if r else f"{Path(path).name}: no cycles"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--water", choices=sorted(HUM_PREFIX), default=WATER_DEFAULT,
                    help=f"source of the water content (default {WATER_DEFAULT})")
    a = ap.parse_args()
    files = sorted(Path(a.run_dir).glob("seac4rs_2013????.npz"), key=lambda f: -f.stat().st_size)
    work = partial(_worker, water=a.water)
    if a.workers > 1:
        from multiprocessing import get_context
        with get_context("fork").Pool(a.workers, initializer=_worker_init) as pool:
            for line in pool.imap_unordered(work, files):
                print(line)
                sys.stdout.flush()
    else:
        _worker_init()
        for f in files:
            print(work(f))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
