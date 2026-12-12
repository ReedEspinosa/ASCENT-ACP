"""Forward-model-error test: coated-sphere (BC core + shell) truths -> homogeneous retrieval.

Truth: a SEAC4RS-like volume distribution (the median v6 retrieval of a flight,
on the TriangleBinBasis), particles with r < r_coat carry a BC core of volume
fraction f_c (core 1.95 + 0.79i, Bond & Bergstrom 2006, wavelength-independent),
shell n_s + i k_s; larger particles are homogeneous shell material. Exact
optics: pymiecoated (coated) and polneph.mie (homogeneous) on a fine ln r grid,
then the same PI-Neph observables as the archive (ln F11, DoLP at 3-176 deg,
473/532/671; PSAP b_abs at 470/532). Noise-free; S from the base error model
of that flight (two-pass). Reports the retrieved mr, mi, SSA, SPH(fine) against
the shell value and the volume-mixing / Maxwell-Garnett effective indices.

Usage: python fme_coated.py [day] [--seac4rs] [--variant=name] [--coated=a0]
--coated=a0 adds the coated-BC error term (polneph.coatedbc) with mean amplitude a0
(0: variance only), scaled by the true BC volume, as the SP2 would supply it.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/Users/wrespino/Synced/Local_Code_MacBook/GEOSmie_TOA/pymiecoated")
import mr_sensitivity as ms  # noqa: E402
from pymiecoated import Mie  # noqa: E402
from polneph import coatedbc, mie, retrieve, run  # noqa: E402

M_BC = complex(1.95, 0.79)
OUT = Path(__file__).resolve().parents[1] / "output"


def particle(r, wl, m_shell, fc, theta):
    """C_ext/V, C_sca/V [1/um] and 4 pi S11/(k^2 V), 4 pi S12/(k^2 V) [1/um]."""
    k = 2 * np.pi / wl
    vol = 4 / 3 * np.pi * r ** 3
    area = np.pi * r ** 2
    if fc <= 0:
        qe, qs, s11, s12 = mie.mie(k * r, m_shell, theta)
    else:
        rc = r * fc ** (1 / 3)
        p = Mie(x=k * rc, m=M_BC, y=k * r, m2=m_shell)
        qe, qs = p.qext(), p.qsca()
        mu = np.cos(np.deg2rad(theta))
        s = np.array([p.S12(u) for u in mu])
        a1, a2 = np.abs(s[:, 0]) ** 2, np.abs(s[:, 1]) ** 2
        s11, s12 = 0.5 * (a1 + a2), 0.5 * (a2 - a1)
    return qe * area / vol, qs * area / vol, 4 * np.pi * s11 / (k ** 2 * vol), 4 * np.pi * s12 / (k ** 2 * vol)


def observe(fm, dvdlnr, lnr, m_shell, fc, r_coat=0.5, ext_bc=0.0, wcoat=1.0):
    """y in the forward model's layout. ext_bc: volume fraction of the fine mode as
    separate bare BC spheres (external mixture) instead of cores. wcoat: fraction of
    the fine-mode volume (at every size) in BC-containing particles with core
    fraction fc; the rest is homogeneous shell material."""
    r = np.exp(lnr)
    y = []
    lnf, dol = [], []
    theta = fm.instrument.phase[0].angles_deg
    cache = {}

    def optics(wl):
        if wl in cache:
            return cache[wl]
        rows = []
        for ri, dv in zip(r, dvdlnr):
            f = fc if ri < r_coat else 0.0
            e, s, x11, x12 = particle(ri, wl, m_shell, f, theta)
            if f > 0 and wcoat < 1.0:
                e0, s0, y11, y12 = particle(ri, wl, m_shell, 0.0, theta)
                e, s, x11, x12 = (wcoat * e + (1 - wcoat) * e0, wcoat * s + (1 - wcoat) * s0,
                                  wcoat * x11 + (1 - wcoat) * y11, wcoat * x12 + (1 - wcoat) * y12)
            if ext_bc > 0 and ri < r_coat:
                eb, sb, x11b, x12b = particle(ri, wl, M_BC, 0.0, theta)
                w = ext_bc
                e, s, x11, x12 = ((1 - w) * e + w * eb, (1 - w) * s + w * sb,
                                  (1 - w) * x11 + w * x11b, (1 - w) * x12 + w * x12b)
            rows.append((e * dv, s * dv, x11 * dv, x12 * dv))
        E = np.trapezoid([q[0] for q in rows], lnr)
        S = np.trapezoid([q[1] for q in rows], lnr)
        X11 = np.trapezoid(np.array([q[2] for q in rows]), lnr, axis=0)
        X12 = np.trapezoid(np.array([q[3] for q in rows]), lnr, axis=0)
        cache[wl] = (E, S, X11, X12)
        return cache[wl]

    ssa = {}
    for c in fm.instrument.phase:
        E, S, X11, X12 = optics(c.wavelength_um)
        lnf.append(np.log(X11))
        dol.append(-X12 / X11)
        ssa[c.name] = S / E
    y = np.concatenate(lnf + dol + [np.array([optics(a.wavelength_um)[0] - optics(a.wavelength_um)[1]])
                                    for a in fm.instrument.absorption])
    return y, ssa, optics(0.532)[1]


def maxwell_garnett(m_host, m_inc, f):
    e1, e2 = m_host ** 2, m_inc ** 2
    e = e1 * (e2 + 2 * e1 + 2 * f * (e2 - e1)) / (e2 + 2 * e1 - f * (e2 - e1))
    return np.sqrt(e)


def main(day="20130827", seac4rs=False, variant="base", coated=None):
    z = np.load(OUT / "run_v6" / f"seac4rs_{day}.npz")
    nm = list(z["names"])
    lv = [i for i, s in enumerate(nm) if s.startswith("lnV:")]
    k = int(np.argsort(z["bsca532_meas"])[len(z["bsca532_meas"]) // 2])
    V = np.exp(z["x"][k, lv])
    ms._setup(day, ms.VARIANTS[variant])
    print(f"retrieval variant: {variant} {ms.VARIANTS[variant]}")
    fm, cov = ms._S["fm"], ms._S["cov"]
    lo, hi = fm.basis.support_lnr()
    lnr = np.linspace(lo, hi, 220)
    dvdlnr = V @ fm.basis.evaluate(lnr)
    lay = fm.layout
    print(f"{day} cycle {k}: truth PSD = its v6 retrieval; V fine/coarse "
          f"{V[np.array(fm.basis.groups) == 'fine'].sum():.2f}/{V[np.array(fm.basis.groups) == 'coarse'].sum():.2f} um3/cm3")
    cb = coatedbc.CoatedBC(fm, amplitude=(coated, 0.5)) if coated is not None else None
    v_bc_host = np.trapezoid(np.where(np.exp(lnr) < 0.5, dvdlnr, 0.0), lnr)     # volume that can carry BC
    print(f"coated-BC error term: {'off' if cb is None else f'on, mean amplitude {coated}'}")
    print(f"{'case':>28} {'mr532':>6} {'n_vol':>6} {'bias':>7} {'sig_mr':>6} {'mi532':>7} {'k_MG':>7} {'SSA':>6} "
          f"{'SSAtr':>6} {'SPHf':>5} {'chi2/n':>6}")
    m_s = complex(1.52, 0.003)
    if seac4rs:      # SEAC4RS-like: bulk BC 0.9 % of fine volume, non-absorbing shell
        m_s = complex(1.52, 0.0)
        cases = [("homogeneous 1.52+0i", 0.0, 0.0, 1.0), ("0.9% core in all", 0.009, 0.0, 1.0),
                 ("4.5% core in 20% vol", 0.045, 0.0, 0.2), ("9% core in 10% vol", 0.09, 0.0, 0.1),
                 ("18% core in 5% vol", 0.18, 0.0, 0.05), ("external BC 0.9%", 0.0, 0.009, 1.0)]
    else:
        cases = [("homogeneous 1.52 (check)", 0.0, 0.0), ("core 1% fine", 0.01, 0.0), ("core 2% fine", 0.02, 0.0),
             ("core 5% fine", 0.05, 0.0), ("core 10% fine", 0.10, 0.0), ("external BC 2%", 0.0, 0.02)]
        cases = [c + (1.0,) for c in cases]
    for name, fc, ext, w in cases:
        y, ssa_t, bsca = observe(fm, dvdlnr, lnr, m_s, fc, ext_bc=ext, wcoat=w)
        prior = run.cycle_prior(fm, ms._S["cfg"], bsca)
        mask = np.isfinite(y)
        me = None
        if cb is not None:
            bc_vol = (fc * w + ext) * v_bc_host
            me = lambda x, bc_vol=bc_vol: cb.terms(x, bc_vol)[:2]  # noqa: E731
        res, _ = retrieve.solve_two_pass(fm, y, cov, mask=mask, prior=prior, model_error=me, T=308.0, P=75000.0)
        p = fm.products(res.x)
        f = fc * w + ext
        nvol = (1 - f) * m_s + f * M_BC
        mg = maxwell_garnett(m_s, M_BC, f)
        print(f"{name:>28} {res.x[lay.index['mr:g532']]:6.3f} {nvol.real:6.3f} "
              f"{res.x[lay.index['mr:g532']] - nvol.real:+7.3f} {res.sigma[lay.index['mr:g532']]:6.3f} "
              f"{np.exp(res.x[lay.index['lnmi:g532']]):7.4f} {mg.imag:7.4f} {p['g532']['ssa']:6.3f} "
              f"{ssa_t['g532']:6.3f} {p['sph']['fine']:5.2f} {res.chi2 / res.n_obs:6.3f}", flush=True)


if __name__ == "__main__":
    var = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--variant=")), "base")
    coat = next((float(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--coated=")), None)
    main(*([a for a in sys.argv[1:2] if not a.startswith("--")] or ["20130827"]), seac4rs="--seac4rs" in sys.argv,
         variant=var, coated=coat)
