"""Water content from DASH-SP growth factors and the solution branch of the sulfate salts.

The default source of the water content since 0.4.0; ``polara.humidify --water frh`` gives the kappa
fitted to the LARGE f(RH) instead (ERROR_MODEL.md Sect. 6.1h). No AMS data and no ISARA output is used.

1. Each DASH-SP row (dry diameter, RH, growth factor) gives one kappa at its own water activity
   (RH over the droplet, Kelvin term included).
2. kappa of a salt solution is not a constant: it rises as the water activity falls. The shape
   S(RH) = kappa_salt(RH) / kappa_salt(80%) comes from the laboratory water activities and densities
   of Tang and Munkelwitz (1994, J. Geophys. Res. 99, 18801, Table 1), which extend into the
   supersaturated solution. It moves the DASH-SP kappa to 80% RH and from there to any other RH.
3. The salt is not known without a composition measurement. The two ends taken are ammonium sulfate
   and ammonium bisulfate: the central shape is their mean and half their difference is carried as a
   1-sigma uncertainty.

Assumptions: the particles are a solution at every RH (metastable branch, no crystallization), one
kappa for all sizes (DASH-SP selects dry diameters of about 0.2-0.28 um), and the organic part of kappa
follows the same shape as the salt. A flat organic kappa would give less water at low RH, towards
the bisulfate end.
"""
import numpy as np

from . import ingest

RH_REF = 80.0                    # kappa of this module is quoted at this RH
# Tang and Munkelwitz (1994), Table 1, 25 C: a_w = 1 + sum C_i x^i, density = 0.9971 + sum A_i x^i,
# x = solute weight percent up to x_max. rho_dry: density of the crystalline salt.
SALTS = {
    "ammonium_sulfate": dict(C=(-2.715e-3, 3.113e-5, -2.336e-6, 1.412e-8), A=(5.92e-3, -5.036e-6, 1.024e-8),
                             x_max=78.0, rho_dry=1.769),
    "ammonium_bisulfate": dict(C=(-3.05e-3, -2.94e-5, -4.43e-7), A=(5.87e-3, -1.89e-6, 1.763e-7),
                               x_max=97.0, rho_dry=1.78),
}
KELVIN_NM = 2.1                  # 4 sigma M_w / (R T rho_w) for water at 25 C
DASH_RH_RANGE = (80.0, 95.0)     # below: ammonium sulfate may not have dissolved (deliquescence at 80%);
#                                  above: the RH uncertainty dominates kappa
SIGMA_GF_REL = 0.03              # growth factor, ICARTT header ("<3%"); taken as common to all rows
SIGMA_RH_DASH = 1.5              # % RH, 1 sigma (assumed; the header gives no value)
DASH_WINDOWS = ((60.0, "dash"), (300.0, "dash_300s"))   # seconds added on both sides of the cycle
DASH_MIN_ROWS = 3


def salt_solution(name, x):
    """(water activity, kappa) of a salt solution of x weight percent."""
    s = SALTS[name]
    x = np.asarray(x, float)
    aw = 1.0 + sum(c * x ** (i + 1) for i, c in enumerate(s["C"]))
    rho = 0.9971 + sum(a * x ** (i + 1) for i, a in enumerate(s["A"]))
    g3 = s["rho_dry"] / rho * 100.0 / x                # solution volume per volume of dry salt
    return aw, (g3 - 1.0) * (1.0 - aw) / aw


class SaltShape:
    """S(RH) = kappa(RH) / kappa(RH_REF). sulfate = 1: ammonium sulfate, 0: ammonium bisulfate, in
    between: linear mix of the two shapes. Beyond the most concentrated solution of the laboratory
    data (a_w of about 0.39 for ammonium sulfate) kappa is held at its last value."""
    _tab = {}

    def __init__(self, sulfate=0.5):
        self.sulfate = float(sulfate)

    @classmethod
    def _curve(cls, name, rh):
        if name not in cls._tab:
            aw, k = salt_solution(name, np.linspace(0.5, SALTS[name]["x_max"], 4000))
            o = np.argsort(aw)
            cls._tab[name] = (aw[o], k[o] / np.interp(RH_REF / 100.0, aw[o], k[o]))
        aw, s = cls._tab[name]
        return np.interp(np.asarray(rh, float) / 100.0, aw, s)

    def __call__(self, rh):
        w = self.sulfate
        return w * self._curve("ammonium_sulfate", rh) + (1.0 - w) * self._curve("ammonium_bisulfate", rh)


SHAPES = (SaltShape(0.0), SaltShape(0.5), SaltShape(1.0))      # low end, central, high end


def dash_kappa(dp_nm, rh, gf):
    """kappa of a DASH-SP row and its water activity [%] (Kelvin term at the wet diameter)."""
    aw = np.asarray(rh, float) / 100.0 / np.exp(KELVIN_NM / (np.asarray(gf, float) * np.asarray(dp_nm, float)))
    return (np.asarray(gf, float) ** 3 - 1.0) * (1.0 - aw) / aw, 100.0 * aw


def read_dash(day, base=ingest.SEAC4RS_DIR):
    """dict of the usable DASH-SP rows of a flight (t, dp, rh, gf), or None without a file."""
    try:
        c, d, _ = ingest.read_ict(ingest._one(base / f"SEAC4RS-DASH-SP_DC8_{day}_*.ict"))
    except FileNotFoundError:
        return None
    t, dp, rh, gf = (d[:, c.index(k)] for k in ("UTC_mid_time", "Dp", "RH", "GF"))
    ok = np.isfinite(t) & np.isfinite(dp) & np.isfinite(gf) & (rh >= DASH_RH_RANGE[0]) & (rh <= DASH_RH_RANGE[1])
    return dict(t=t[ok], dp=dp[ok], rh=rh[ok], gf=gf[ok])


class DashAnchor:
    """kappa at RH_REF for a time span, for each of SHAPES, from the DASH-SP rows of one flight."""

    def __init__(self, rows):
        self.t = rows["t"]
        k, aw = dash_kappa(rows["dp"], rows["rh"], rows["gf"])
        self.k80 = np.array([k / s(aw) for s in SHAPES])                     # (shape, row)
        # instrument 1 sigma of each row, common to the rows of a window (central shape)
        hi, lo = (dash_kappa(rows["dp"], rows["rh"] + e, rows["gf"])[0] for e in (-0.5, 0.5))
        dk_gf = 3.0 * rows["gf"] ** 3 * (100.0 - aw) / aw * SIGMA_GF_REL
        self.sig = np.hypot(dk_gf, (hi - lo) * SIGMA_RH_DASH) / SHAPES[1](aw)

    def _summary(self, sel, whole_flight=False):
        k = self.k80[:, sel]
        sd = float(np.std(k[1]))
        scatter = sd if whole_flight else sd / np.sqrt(sel.sum())
        return np.median(k, axis=1), float(np.hypot(np.median(self.sig[sel]), scatter))

    def at(self, a, b):
        """(kappa per shape, 1 sigma, source, rows used) for the span a to b [s]. Falls back to a wider
        window and then to the flight median with the spread of the flight."""
        for pad, name in DASH_WINDOWS:
            sel = (self.t >= a - pad) & (self.t <= b + pad)
            if sel.sum() >= DASH_MIN_ROWS:
                return (*self._summary(sel), name, int(sel.sum()))
        sel = np.ones(self.t.size, bool)
        if sel.sum() >= DASH_MIN_ROWS:
            return (*self._summary(sel, whole_flight=True), "dash_flight", int(sel.sum()))
        return np.full(len(SHAPES), np.nan), np.nan, "none", 0
