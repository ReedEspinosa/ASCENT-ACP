#!/usr/bin/env python
"""Diagnostic pages: POLARA against ISARA in one product file.

    python scripts/plot_polara_vs_isara.py FILE.nc --out DIR [--label NAME]

Each POLARA cycle is paired with the ISARA retrieval of the 60 s window that
holds its midpoint (``window_index`` of the POLARA group), so a window with
two cycles gives two pairs. Used: cycles with ``quality_flag`` 0 and, per
quantity, values that are not prior-dominated; ISARA windows with a
retrieval. Writes numbered PNG pages, one PDF of all of them, and
``summary.json`` / ``summary.md`` with the numbers on the pages.

The two retrievals do not see the same aerosol, which the pages state where
it matters: ISARA is the dry state behind the nephelometer impactor with the
sizer PSD; POLARA is everything the PI-Neph samples (no impactor), retrieved
at the chamber RH, with its own size distribution. POLARA values are taken
at the dry (20% RH) state where the file has one.

Pages:
  01 state: imaginary RI (as retrieved and of the dry state), its
     spectral dependence, real RI, kappa, SSA
  02 optics: scattering, absorption, ambient state
  03 size distribution: fine-mode volume, effective radius, median spectra
  04 differences in units of the stated uncertainties
  05 per-flight medians
  06 altitude profiles
  07 the difference against chamber RH, loading, coarse share, BC fraction
  08+ time series of the flights with the most pairs
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.stats import theilslopes  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nc_windows as nw  # noqa: E402
from plot_version_comparison import binned, density, finish, hists, page  # noqa: E402

C_I, C_P, C_M = nw.C_BLUE, nw.C_ORANGE, nw.C_AQUA      # ISARA, POLARA, measured / archived
R_FINE = 0.5                                           # um, POLARA's fine / coarse split
KAPPA_MIN = 0.03                                       # kappa ratios only above this ISARA kappa
# kappa_source values that are a measurement of the cycle itself, not a flight
# median or a bound: "frh" up to POLARA 0.3, DASH-SP within 5 min from 0.4
KAPPA_FITTED = ("frh", "dash", "dash_300s")
KAPPA_FROM = "from f(RH)"   # set from the file when it is read


def polara_fine_moments(p):
    """Fine-mode (r < R_FINE) volume, effective radius and volume-median radius
    of the POLARA dV/dln r (piecewise linear in ln r between the nodes)."""
    r, dv = p["radius"], p["dvdlnr"]
    x = np.linspace(np.log(r[0]), np.log(R_FINE), 240)
    V, reff, r50 = (np.full(len(dv), np.nan) for _ in range(3))
    for i in np.nonzero(np.isfinite(dv).all(axis=1))[0]:
        y = np.interp(x, np.log(r), dv[i])
        v = np.trapz(y, x)
        if v <= 0:
            continue
        V[i] = v
        reff[i] = v / np.trapz(y / np.exp(x), x)
        c = np.concatenate([[0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))]) / v
        r50[i] = np.exp(np.interp(0.5, c, x))
    return V, reff, r50


def profile(ax, alt_km, series, xlabel, log=False, title=None):
    """Median and interquartile range in 1 km altitude bins: [(values, label, color)]."""
    edges = np.arange(0, 14, 1.0)
    for k, (v, label, color) in enumerate(series):
        ys, q = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (alt_km >= a) & (alt_km < b) & np.isfinite(v)
            if m.sum() < 8:
                continue
            ys.append(0.5 * (a + b) + (k - 0.5) * 0.14)
            q.append(np.percentile(v[m], [25, 50, 75]))
        if not q:
            continue
        q = np.array(q)
        ax.hlines(ys, q[:, 0], q[:, 2], color=color, lw=1.5, alpha=0.55)
        ax.plot(q[:, 1], ys, "o-", color=color, ms=4, lw=1.2, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("altitude (km)")
    if log:
        ax.set_xscale("log")
    if title:
        ax.set_title(title, loc="left")
    ax.legend(fontsize=7.5, loc="upper right")


def run(path, out, label=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    label = label or Path(path).stem
    w = nw.load(path)
    p = nw.load_polara(path)
    global KAPPA_FROM
    KAPPA_FROM = "from DASH-SP" if np.isin(p["kappa_source"], ("dash", "dash_300s")).any() else "from f(RH)"
    if p is None:
        raise SystemExit(f"{path} has no POLARA group")
    lam = p["wavelength"]
    kg = int(np.argmin(np.abs(lam - 532)))
    kb = int(np.argmin(np.abs(lam - 473)))

    # ---- pair cycles with windows
    row = {int(i): k for k, i in enumerate(w["window_index"])}
    iw = np.array([row.get(int(x), -1) if np.isfinite(x) else -1 for x in p["window_index"]])
    good = (iw >= 0) & (p["quality_flag"] == 0)
    good &= w["retrieved"][np.where(iw >= 0, iw, 0)]
    c = np.nonzero(good)[0]              # cycle index of each pair
    i = iw[c]                            # window row of each pair
    n_pairs = len(c)

    def P(name, k=None, flag=None):
        """POLARA value of each pair; NaN where prior-dominated (flag = base name)."""
        a = p[name][c] if k is None else p[name][c, k]
        if flag:
            f = p[flag + "_prior_dominated"]
            f = f[c] if f.ndim == 1 else f[c, k]
            a = np.where(f == 0, a, np.nan)
        return a

    I = lambda name, wl=None: (w.at(name, wl) if wl else w[name])[i]  # noqa: E731,E741
    alt = w["alt"][i] / 1000.0

    # ISARA at the POLARA wavelengths
    k532 = I("iri")
    slope = np.where(np.isfinite(I("iri_slope")), I("iri_slope"), 0.0)
    k473 = k532 * (473.0 / 532.0) ** (-slope)
    # sizer PSD of the windows: archived and adjusted, fine part
    m_arc = nw.moments(w["psd"], w.dp_lo, w.dp_hi, dmax=2 * R_FINE)
    adj = nw.adjusted_psd(w)
    m_adj = nw.moments(adj, w.dp_lo, w.dp_hi, dmax=2 * R_FINE)
    Vp, reff_p, r50_p = polara_fine_moments(p)
    gf_dry = p["growth_factor_dry"]
    with np.errstate(invalid="ignore", divide="ignore"):
        check_int = np.nanmedian(Vp / p["volume_fine"])
    kap_ok = np.where(np.isin(p["kappa_source"][c], KAPPA_FITTED), p["kappa"][c], np.nan)

    head = f"{label}: POLARA ({p['version']}) against ISARA"
    n_note = (f"{n_pairs} pairs of a POLARA cycle (quality_flag 0) with the retrieved ISARA window that holds its "
              f"midpoint; {len(np.unique(i))} windows; prior-dominated POLARA values left out per quantity.")
    S = {"label": label, "n_pairs": int(n_pairs), "n_windows": int(len(np.unique(i))),
         "n_cycles": int(len(p["quality_flag"])), "fine_volume_integration_check": float(check_int)}

    with PdfPages(out / f"{label}_POLARA_vs_ISARA.pdf") as pdf:
        # ---- 01 state
        # POLARA imaginary RI of the chamber state and of the dry (20% RH) state.
        # polara-0.3.1 files carry the dry value; for older ones it is the
        # chamber value times the chamber-to-dry volume ratio (the same thing:
        # volume mixing with non-absorbing water).
        mi_g = P("refractive_index_imag", kg, "refractive_index_imag")
        mi_b = P("refractive_index_imag", kb, "refractive_index_imag")
        has_dry = "refractive_index_imag_dry" in p
        if has_dry:
            mi_g_dry = P("refractive_index_imag_dry", kg, "refractive_index_imag")
            mi_b_dry = P("refractive_index_imag_dry", kb, "refractive_index_imag")
            u_lnmi_dry = p["u_refractive_index_imag_dry"][c, kg]
        else:
            mi_g_dry, mi_b_dry = mi_g * gf_dry[c] ** -3, mi_b * gf_dry[c] ** -3
            u_lnmi_dry = p["u_refractive_index_imag"][c, kg]
        fig, ax = page(f"{head}: retrieved state", 2, 4, size=(15.5, 8.4))
        S["iri_532_chamber"] = density(ax[0, 0], k532, mi_g, "ISARA dry imaginary RI, 532 nm",
                                       "POLARA imaginary RI, 532 nm, chamber RH", log=True,
                                       title="Imaginary RI 532 nm, as retrieved")
        S["iri_532"] = density(ax[0, 1], k532, mi_g_dry, "ISARA dry imaginary RI, 532 nm",
                               "POLARA imaginary RI, 532 nm, at 20% RH", log=True,
                               title="Imaginary RI 532 nm, dry state")
        S["iri_473"] = density(ax[0, 2], k473, mi_b_dry, "ISARA dry imaginary RI, 473 nm (spectral slope)",
                               "POLARA imaginary RI, 473 nm, at 20% RH", log=True,
                               title="Imaginary RI 473 nm, dry state")
        with np.errstate(invalid="ignore", divide="ignore"):
            hists(ax[0, 3], [(k473 / k532, "ISARA", C_I), (mi_b / mi_g, "POLARA", C_P)],
                  "imaginary RI at 473 nm over 532 nm", title="Spectral dependence of the imaginary RI",
                  rng=(0.6, 2.0), vline=1)
        S["rri"] = density(ax[1, 0], I("rri"), P("refractive_index_real_dry", kg, "refractive_index_real"),
                           "ISARA dry real RI", "POLARA real RI at 20% RH, 532 nm", title="Real refractive index")
        S["kappa"] = density(ax[1, 1], I("kappa"), kap_ok, "ISARA kappa", f"POLARA kappa ({KAPPA_FROM})",
                             title="Hygroscopicity kappa")
        S["ssa_dry"] = density(ax[1, 2], I("ssa_dry", 532), P("ssa_dry", kg, "ssa"), "ISARA dry SSA, modeled, 532 nm",
                               "POLARA SSA at 20% RH, 532 nm", title="Dry SSA, 532 nm")
        S["ssa_amb"] = density(ax[1, 3], I("ssa_amb", 532), P("ssa_ambient", kg, "ssa"),
                               "ISARA ambient SSA, modeled, 532 nm", "POLARA ambient SSA, 532 nm",
                               title="Ambient SSA, 532 nm")
        finish(fig, pdf, out, "01_state", n_note + " POLARA retrieves the imaginary RI at the chamber RH; its dry "
               "value is that of the 20% RH state, " + ("as given in the file" if has_dry else
                                                         "computed here from growth_factor_dry (older file)")
               + " (volume mixing with non-absorbing water). ISARA is the dry state behind the impactor, with "
               "one real RI for all wavelengths.")

        # ---- 02 optics
        fig, ax = page(f"{head}: scattering, absorption and the ambient state", 2, 3)
        S["sca_dry"] = density(ax[0, 0], I("sca_dry", 532), P("scattering_dry", kg, "scattering"),
                               "ISARA modeled dry scattering, 532 nm (Mm$^{-1}$)",
                               "POLARA scattering at 20% RH, 532 nm (Mm$^{-1}$)", log=True,
                               title="Dry scattering, 532 nm")
        S["abs"] = density(ax[0, 1], I("abs_dry", 532), P("absorption", kg, "absorption"),
                           "ISARA modeled dry absorption, 532 nm (Mm$^{-1}$)", "POLARA absorption, 532 nm (Mm$^{-1}$)",
                           log=True, title="Absorption, 532 nm")
        S["sca_amb"] = density(ax[0, 2], I("sca_amb", 532), P("scattering_ambient", kg, "scattering"),
                               "ISARA modeled ambient scattering, 532 nm (Mm$^{-1}$)",
                               "POLARA ambient scattering, 532 nm (Mm$^{-1}$)", log=True,
                               title="Ambient scattering, 532 nm")
        with np.errstate(invalid="ignore", divide="ignore"):
            r_sca = P("scattering_dry", kg, "scattering") / I("sca_dry", 532)
            r_pin = p["scattering"][c, kg] / p["scattering_532_measured"][c]
            r_psap = P("absorption", kg, "absorption") / I("abs_meas", 532)
        cf = I("coarse_frac")
        binned(ax[1, 0], cf, r_sca, "ISARA coarse share of 550 nm scattering",
               "dry scattering, POLARA / ISARA", log=True, color=C_P, ref=1.0, label="median, interquartile band")
        xs = np.logspace(-3, np.log10(0.6), 50)
        ax[1, 0].plot(xs, 1 / (1 - xs), color=nw.MUTED, lw=1.2, ls="--", label="expected if the excess is the coarse mode")
        ax[1, 0].legend(fontsize=7.5, loc="upper left")
        ax[1, 0].set_title("Scattering excess against coarse share", loc="left")
        S["gf_amb"] = density(ax[1, 1], I("gf_ambient"), p["growth_factor_ambient"][c] / gf_dry[c],
                              "ISARA ambient growth factor", "POLARA ambient growth factor (ambient / 20% RH)",
                              title="Ambient diameter growth factor", ratio=True)
        hists(ax[1, 2], [(r_pin, "scattering / PI-Neph archived", C_P),
                         (r_psap, "absorption / PSAP window mean", C_M)], "POLARA over the measurement, 532 nm",
              title="POLARA against the measurements it fits", rng=(0.7, 1.4), vline=1)
        S["polara_over_pineph_sca"] = [float(x) for x in nw.qstats(r_pin)[:3]]
        S["polara_over_psap_abs"] = [float(x) for x in nw.qstats(r_psap)[:3]]
        S["sca_excess_vs_coarse"] = [float(np.nanmedian(r_sca[cf < 0.02])), float(np.nanmedian(r_sca[cf > 0.1]))]
        finish(fig, pdf, out, "02_optics",
               "ISARA is behind the 1 um impactor and POLARA is not, so POLARA scattering includes the coarse mode. "
               "Both absorption values are tied to the same PSAP. POLARA absorption is assumed unchanged by water.")

        # ---- 03 size distribution
        fig, ax = page(f"{head}: fine-mode size distribution (radius below {R_FINE} µm)", 2, 4)
        S["vfine_arc"] = density(ax[0, 0], m_arc["V"][i], p["volume_fine_dry"][c],
                                 "sizer PSD, as archived (µm$^3$ cm$^{-3}$)", "POLARA at 20% RH (µm$^3$ cm$^{-3}$)",
                                 log=True, title="Fine volume, against archived sizers")
        S["vfine_adj"] = density(ax[0, 1], m_adj["V"][i], p["volume_fine_dry"][c],
                                 "ISARA adjusted PSD (µm$^3$ cm$^{-3}$)", "POLARA at 20% RH (µm$^3$ cm$^{-3}$)",
                                 log=True, title="Fine volume, against ISARA fit state")
        S["reff_arc"] = density(ax[0, 2], m_arc["reff"][i], (reff_p * gf_dry)[c], "sizer PSD, as archived (µm)",
                                "POLARA at 20% RH (µm)", title="Fine r_eff, against archived sizers",
                                ratio=True)
        S["reff_adj"] = density(ax[0, 3], m_adj["reff"][i], (reff_p * gf_dry)[c], "ISARA adjusted PSD (µm)",
                                "POLARA at 20% RH (µm)", title="Fine r_eff, against ISARA fit state",
                                ratio=True)
        load = I("sca_meas", 550)
        t1, t2 = np.nanpercentile(load, [33.3, 66.7])
        rs = w.dp / 2.0
        names = (f"lowest third (below {t1:.0f} Mm$^{{-1}}$)", f"middle third ({t1:.0f} to {t2:.0f} Mm$^{{-1}}$)",
                 f"highest third (above {t2:.0f} Mm$^{{-1}}$)")
        masks = (load <= t1, (load > t1) & (load <= t2), load > t2)
        for a, m, name in zip(ax[1, :3], masks, names):
            a.plot(rs, np.nanmedian(w["psd"][i][m], axis=0) * np.pi / 6 * w.dp ** 3 / np.log(10), color=C_M, lw=1.8,
                   label="sizers, as archived")
            a.plot(rs, np.nanmedian(adj[i][m], axis=0) * np.pi / 6 * w.dp ** 3 / np.log(10), color=C_I, lw=1.8,
                   label="ISARA adjusted")
            a.plot(p["radius"] * np.nanmedian(gf_dry[c][m]), np.nanmedian(p["dvdlnr"][c][m], axis=0), color=C_P,
                   lw=1.8, marker="o", ms=3.5, label="POLARA")
            a.axvline(R_FINE, color=nw.MUTED, lw=0.8, ls=":")
            a.set_xscale("log")
            a.set_xlim(0.01, 3.5)
            a.set_xlabel("radius (µm)")
            a.set_ylabel("dV/dln r (µm$^3$ cm$^{-3}$)")
            a.set_title(f"Median, {name}", loc="left", fontsize=8.5)
            a.legend(fontsize=7.5, loc="upper right", handlelength=1.4)
        with np.errstate(invalid="ignore", divide="ignore"):
            hists(ax[1, 3], [(p["volume_fine_dry"][c] / m_arc["V"][i], "POLARA / archived", C_M),
                             (p["volume_fine_dry"][c] / m_adj["V"][i], "POLARA / ISARA adjusted", C_I)],
                  "fine volume ratio", title="Fine volume ratio", log=True, rng=(0.3, 6))
        finish(fig, pdf, out, "03_size_distribution",
               "Sizer moments over diameters up to 1 µm, before the impactor weighting. POLARA radii are scaled to "
               "20% RH with its growth factor; its spectrum is the chamber-RH retrieval and its nodes below 0.07 µm "
               "and above 1 µm are mostly prior. Loading thirds by the measured dry 550 nm scattering.")

        # ---- 04 z-scores
        fig, ax = page(f"{head}: difference in units of the combined stated uncertainty", 1, 4, size=(13.5, 4.8))
        with np.errstate(invalid="ignore", divide="ignore"):
            z = {
                "ln imaginary RI, 532 nm": np.log(mi_g_dry / k532) / np.hypot(u_lnmi_dry, I("u_iri") / k532),
                "kappa": (kap_ok - I("kappa")) / np.hypot(p["u_kappa"][c], I("u_kappa")),
                "dry SSA, 532 nm": ((P("ssa_dry", kg, "ssa") - I("ssa_dry", 532))
                                    / np.hypot(p["u_ssa_dry"][c, kg], I("u_ssa_dry", 532))),
                "real RI": ((P("refractive_index_real_dry", kg, "refractive_index_real") - I("rri"))
                            / np.hypot(p["u_refractive_index_real_dry"][c, kg], I("u_rri"))),
            }
        xg = np.linspace(-5, 5, 201)
        S["z"] = {}
        for a, (name, v) in zip(ax[0], z.items()):
            hists(a, [(v, "POLARA minus ISARA", C_P)], "difference / combined sigma", title=name, rng=(-5, 5), bins=50,
                  vline=0)
            a.plot(xg, np.exp(-0.5 * xg ** 2) / np.sqrt(2 * np.pi) * 0.2, color=nw.MUTED, lw=1.2, ls="--",
                   label="unit normal")
            a.legend(fontsize=7.5, loc="upper left", handlelength=1.2)
            vv = v[np.isfinite(v)]
            S["z"][name] = {"median": float(np.median(vv)), "sd": float(np.std(vv)),
                            "within_1": float((np.abs(vv) < 1).mean()), "within_2": float((np.abs(vv) < 2).mean()),
                            "n": int(len(vv))}
            a.text(0.97, 0.6, f"sd {np.std(vv):.2f}\n|z| < 1: {100 * (np.abs(vv) < 1).mean():.0f}%\n"
                   f"|z| < 2: {100 * (np.abs(vv) < 2).mean():.0f}%", transform=a.transAxes, ha="right", fontsize=8)
        finish(fig, pdf, out, "04_uncertainty_scaled",
               "If the two retrievals were independent, saw the same aerosol and stated complete uncertainties, each "
               "histogram would follow the unit normal (68% within 1, 95% within 2). They share the PSAP absorption "
               "and the LARGE f(RH), so imaginary RI, SSA and kappa are expected to sit closer than that.")

        # ---- 05 per flight
        fig, ax = page(f"{head}: per-flight medians of the pairs (bars: interquartile range)", 4, 1, size=(13.5, 9.5))
        fnum = w.flight_numbers[w["flight"][i]]
        flights = np.unique(fnum)
        rows = (("dry real RI", I("rri"), P("refractive_index_real_dry", kg, "refractive_index_real"), False),
                ("imaginary RI, 532 nm", k532, mi_g_dry, True),
                ("kappa", I("kappa"), kap_ok, False),
                ("dry SSA, 532 nm", I("ssa_dry", 532), P("ssa_dry", kg, "ssa"), False))
        S["per_flight"] = {}
        for a, (ylabel, vi, vp, log) in zip(ax[:, 0], rows):
            med_i, med_p = [], []
            for series, col, dx, name, store in ((vi, C_I, -0.16, "ISARA", med_i), (vp, C_P, 0.16, "POLARA", med_p)):
                xs, q = [], []
                for j, fn in enumerate(flights):
                    m = (fnum == fn) & np.isfinite(vi) & np.isfinite(vp)
                    if m.sum() < 8:
                        store.append(np.nan)
                        continue
                    xs.append(j + dx)
                    q.append(np.percentile(series[m], [25, 50, 75]))
                    store.append(q[-1][1])
                if q:
                    q = np.array(q)
                    a.vlines(xs, q[:, 0], q[:, 2], color=col, lw=1.5, alpha=0.6)
                    a.plot(xs, q[:, 1], "o", color=col, ms=4.5, label=name)
            mi_, mp_ = np.array(med_i), np.array(med_p)
            okf = np.isfinite(mi_) & np.isfinite(mp_)
            if okf.sum() > 3:
                rr = np.corrcoef(np.log(mi_[okf]) if log else mi_[okf], np.log(mp_[okf]) if log else mp_[okf])[0, 1]
                S["per_flight"][ylabel] = {"r_between_flights": float(rr), "n_flights": int(okf.sum())}
                a.text(0.995, 0.04, f"r between flight medians {rr:.2f} ({okf.sum()} flights)", transform=a.transAxes,
                       ha="right", fontsize=8, color=nw.MUTED)
            a.set_ylabel(ylabel)
            if log:
                a.set_yscale("log")
            a.set_xticks(range(len(flights)))
            a.set_xticklabels([])
        ax[0, 0].legend(ncol=2, fontsize=8, loc="upper right")
        ax[-1, 0].set_xticklabels([w.dates[list(w.flight_numbers).index(fn)][5:] for fn in flights], rotation=90,
                                  fontsize=7.5)
        ax[-1, 0].set_xlabel("flight date (2013)")
        finish(fig, pdf, out, "05_per_flight", "Flights with at least 8 pairs in which both values are usable.")

        # ---- 06 altitude profiles
        fig, ax = page(f"{head}: altitude profiles of the pairs (median, interquartile range, 1 km bins)", 1, 5,
                       size=(14.5, 5.6))
        profile(ax[0, 0], alt, [(k532, "ISARA", C_I), (mi_g_dry, "POLARA", C_P)], "imaginary RI, 532 nm",
                log=True, title="Imaginary RI")
        profile(ax[0, 1], alt, [(I("kappa"), "ISARA", C_I), (kap_ok, "POLARA", C_P)], "kappa", title="Kappa")
        profile(ax[0, 2], alt, [(I("ssa_dry", 532), "ISARA", C_I), (P("ssa_dry", kg, "ssa"), "POLARA", C_P)],
                "dry SSA, 532 nm", title="Dry SSA")
        profile(ax[0, 3], alt, [(I("rri"), "ISARA", C_I),
                                (P("refractive_index_real_dry", kg, "refractive_index_real"), "POLARA", C_P)],
                "dry real RI", title="Real RI")
        profile(ax[0, 4], alt, [(m_adj["V"][i], "ISARA adjusted PSD", C_I), (p["volume_fine_dry"][c], "POLARA", C_P)],
                "fine volume (µm$^3$ cm$^{-3}$)", log=True, title="Fine volume")
        finish(fig, pdf, out, "06_altitude_profiles", "Bins with at least 8 pairs.")

        # ---- 07 difference against conditions
        fig, ax = page(f"{head}: where the differences sit", 2, 4)
        with np.errstate(invalid="ignore", divide="ignore"):
            r_iri = mi_g_dry / k532
            r_iri_raw = mi_g / k532
        # kappa as a ratio: the difference grows with kappa itself, and kappa
        # rises with humidity, so a difference against chamber RH misleads
        with np.errstate(invalid="ignore", divide="ignore"):
            r_k = np.where(I("kappa") > KAPPA_MIN, kap_ok / I("kappa"), np.nan)
        okk = np.isfinite(kap_ok) & np.isfinite(I("kappa"))
        slope, icpt = theilslopes(kap_ok[okk], I("kappa")[okk])[:2]
        q = nw.qstats(r_k)
        S["kappa_ratio"] = {"p10": q[0], "p50": q[1], "p90": q[2], "n": q[3], "theil_sen_slope": float(slope),
                            "theil_sen_intercept": float(icpt)}
        xs = ((p["relative_humidity_chamber"][c], "PI-Neph chamber RH (%)", False, "Against chamber RH"),
              (load, "measured dry scattering, 550 nm (Mm$^{-1}$)", True, "Against loading"),
              (cf, "ISARA coarse share of scattering", True, "Against coarse share"),
              (p["bc_volume_fraction"][c] * 100, "BC share of the fine volume (%)", True, "Against BC share"))
        for j, (x, xl, lg, title) in enumerate(xs):
            binned(ax[0, j], x, r_iri, xl, "imaginary RI 532 nm, POLARA / ISARA", log=lg, ref=1.0, color=C_P,
                   label="dry state (20% RH)")
            binned(ax[1, j], x, r_k, xl, "kappa, POLARA / ISARA", log=lg, ref=1.0, color=C_P)
            ax[1, j].set_ylim(0.8, max(1.6, 1.05 * float(np.nanquantile(r_k, 0.9))))
            ax[0, j].set_title(title, loc="left")
        binned(ax[0, 0], xs[0][0], r_iri_raw, xs[0][1], "imaginary RI 532 nm, POLARA / ISARA", log=False, ref=None,
               color=C_M, label="as retrieved (chamber RH)")
        ax[0, 0].legend(fontsize=7.5, loc="upper right")
        finish(fig, pdf, out, "07_difference_vs_conditions",
               "Median and interquartile band in ten quantile bins of the x variable. The POLARA imaginary RI is "
               "that of the 20% RH state, except the second line of the first panel. Kappa ratio for "
               f"ISARA kappa above {KAPPA_MIN}; over all pairs POLARA kappa = {slope:.2f} x ISARA kappa "
               f"{icpt:+.3f} (Theil-Sen).")

        # ---- 08+ time series
        counts = sorted(((int((fnum == fn).sum()), int(fn)) for fn in flights), reverse=True)[:4]
        allc = p["quality_flag"] == 0
        for n_page, (cnt, fn) in enumerate(counts, 8):
            fi = list(w.flight_numbers).index(fn)
            mw = (w["flight"] == fi) & w["retrieved"]
            mc = allc & (p["flight_number"] == fn)
            tw = w["t_start"][mw] / 3600.0 + 1 / 120.0
            tc = p["time_mid"][mc] / 3600.0
            fig, ax = page(f"{head}: flight of {w.dates[fi]} ({cnt} pairs)", 6, 1, size=(13.5, 11))

            def pol(name, k=None, flag=None):
                a = p[name][mc] if k is None else p[name][mc, k]
                if flag:
                    f = p[flag + "_prior_dominated"]
                    a = np.where((f[mc] if f.ndim == 1 else f[mc, k]) == 0, a, np.nan)
                return a
            series = (
                ("imaginary RI\n532 nm", w["iri"][mw],
                 pol("refractive_index_imag_dry", kg, "refractive_index_imag") if has_dry else
                 pol("refractive_index_imag", kg, "refractive_index_imag") * gf_dry[mc] ** -3, True),
                ("kappa", w["kappa"][mw], np.where(np.isin(p["kappa_source"][mc], KAPPA_FITTED), p["kappa"][mc], np.nan), False),
                ("dry SSA\n532 nm", w.at("ssa_dry", 532)[mw], pol("ssa_dry", kg, "ssa"), False),
                ("dry real RI", w["rri"][mw], pol("refractive_index_real_dry", kg, "refractive_index_real"), False),
                ("dry scattering\n532 nm (Mm$^{-1}$)", w.at("sca_dry", 532)[mw], pol("scattering_dry", kg, "scattering"),
                 True),
                ("fine volume\n(µm$^3$ cm$^{-3}$)", m_adj["V"][mw], p["volume_fine_dry"][mc], True))
            for a, (ylabel, vi, vp, log) in zip(ax[:, 0], series):
                a.plot(tw, vi, ".", color=C_I, ms=4, label="ISARA (60 s windows)")
                a.plot(tc, vp, ".", color=C_P, ms=4, label="POLARA (cycles)")
                a.set_ylabel(ylabel)
                if log:
                    a.set_yscale("log")
            alt_ax = ax[0, 0]
            alt_ax.legend(ncol=2, fontsize=8, loc="upper right")
            ax[-1, 0].set_xlabel("hours since UTC midnight of the takeoff day")
            for a in ax[:-1, 0]:
                a.set_xticklabels([])
                a.set_xlim(ax[-1, 0].get_xlim())
            lo = min(tw.min() if len(tw) else 99, tc.min() if len(tc) else 99)
            hi = max(tw.max() if len(tw) else 0, tc.max() if len(tc) else 0)
            for a in ax[:, 0]:
                a.set_xlim(lo - 0.05, hi + 0.05)
            finish(fig, pdf, out, f"{n_page:02d}_flight_{w.dates[fi]}",
                   "All retrieved ISARA windows and all POLARA cycles with quality_flag 0 of the flight, paired or not.")

    json.dump(S, open(out / "summary.json", "w"), indent=1, default=float)

    def line(name, key, fmt, what):
        q = S.get(key)
        return (f"| {name} | n/a | | | |" if not q else
                f"| {name} | {q['p50']:{fmt}} | {q['p10']:{fmt}} to {q['p90']:{fmt}} | {q['r']:.2f} | {q['n']} |")
    md = [f"# POLARA against ISARA: {label}", "",
          f"{n_pairs} pairs (cycle with quality_flag 0, window retrieved) in {S['n_windows']} windows, of "
          f"{S['n_cycles']} cycles in the file. Ratios and differences are POLARA over, or minus, ISARA.", "",
          "| quantity | median | p10 to p90 | r | pairs |", "|---|---|---|---|---|",
          line("imaginary RI 532 nm as retrieved (chamber RH), ratio", "iri_532_chamber", ".2f", ""),
          line("imaginary RI 532 nm, dry state (20% RH), ratio", "iri_532", ".2f", ""),
          line("imaginary RI 473 nm, dry state (20% RH), ratio", "iri_473", ".2f", ""),
          line("real RI (dry), difference", "rri", "+.3f", ""), line("kappa, difference", "kappa", "+.3f", ""),
          f"| kappa, ratio (ISARA kappa above {KAPPA_MIN}); Theil-Sen slope {S['kappa_ratio']['theil_sen_slope']:.2f} | "
          f"{S['kappa_ratio']['p50']:.2f} | {S['kappa_ratio']['p10']:.2f} to {S['kappa_ratio']['p90']:.2f} | | "
          f"{S['kappa_ratio']['n']} |",
          line("dry SSA 532 nm, difference", "ssa_dry", "+.3f", ""),
          line("ambient SSA 532 nm, difference", "ssa_amb", "+.3f", ""),
          line("dry scattering 532 nm, ratio", "sca_dry", ".2f", ""), line("absorption 532 nm, ratio", "abs", ".2f", ""),
          line("ambient scattering 532 nm, ratio", "sca_amb", ".2f", ""),
          line("ambient growth factor, ratio", "gf_amb", ".3f", ""),
          f"| POLARA scattering over the archived PI-Neph scattering, 532 nm | {S['polara_over_pineph_sca'][1]:.2f} | "
          f"{S['polara_over_pineph_sca'][0]:.2f} to {S['polara_over_pineph_sca'][2]:.2f} | | |",
          f"| POLARA absorption over the window-mean PSAP, 532 nm | {S['polara_over_psap_abs'][1]:.2f} | "
          f"{S['polara_over_psap_abs'][0]:.2f} to {S['polara_over_psap_abs'][2]:.2f} | | |",
          line("fine volume against archived sizers, ratio", "vfine_arc", ".2f", ""),
          line("fine volume against ISARA adjusted PSD, ratio", "vfine_adj", ".2f", ""),
          line("fine effective radius against archived sizers, ratio", "reff_arc", ".2f", ""),
          line("fine effective radius against ISARA adjusted PSD, ratio", "reff_adj", ".2f", ""), "",
          "Differences in units of the combined stated uncertainty:", "",
          "| quantity | median z | sd of z | share within 1 | share within 2 | pairs |", "|---|---|---|---|---|---|"]
    for name, q in S["z"].items():
        md.append(f"| {name} | {q['median']:+.2f} | {q['sd']:.2f} | {100 * q['within_1']:.0f}% | "
                  f"{100 * q['within_2']:.0f}% | {q['n']} |")
    md += ["", "Correlation of the per-flight medians:", ""]
    for name, q in S["per_flight"].items():
        md.append(f"- {name}: r = {q['r_between_flights']:.2f} over {q['n_flights']} flights")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print(f"{label}: {n_pairs} pairs; pages in {out}; fine-volume integration check {check_int:.3f}")
    return S


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("nc")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default=None)
    a = ap.parse_args(argv)
    run(a.nc, a.out, a.label)


if __name__ == "__main__":
    main()
