#!/usr/bin/env python
"""Diagnostic pages: one product version against an earlier one, per file.

    python scripts/plot_version_comparison.py NEW.nc OLD.nc --out DIR [--label NAME]

Writes numbered PNG pages and one PDF of all of them to DIR, plus
``summary.json`` (medians of the changes on the matched windows) that
``--collect`` turns into the cross-campaign page and table:

    python scripts/plot_version_comparison.py --collect DIR1 DIR2 ... --out DIR

Windows are matched on (flight date, minute of the window start). Extensive
values of the new file are put on the basis of the old one where the measured
scattering shows that the new file was converted from STP to ambient
(``nc_windows.basis_factor``), so the pages show the retrieval change and not
the basis change. Reads V7 and later layouts.

Pages:
  01 retrieved state on matched windows (new against old)
  02 distributions of the state and the humidified products
  03 closure: modeled over measured, both versions
  04 size distribution: moments and median spectra
  05 per-flight medians
  06 reported uncertainties
  07 the change against loading, altitude, coarse share and PSD correction
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nc_windows as nw  # noqa: E402

C_NEW, C_OLD, C_THIRD = nw.C_BLUE, nw.C_ORANGE, nw.C_AQUA
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": nw.MUTED,
    "axes.labelcolor": nw.INK, "text.color": nw.INK, "xtick.color": nw.MUTED, "ytick.color": nw.MUTED,
    "axes.grid": True, "grid.color": nw.GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 130,
})


# --------------------------------------------------------------------------- #
# small plotting pieces
# --------------------------------------------------------------------------- #
def _lims(x, y, log, pad=0.04, q=(0.5, 99.5)):
    v = np.concatenate([x, y])
    v = v[np.isfinite(v) & ((v > 0) if log else True)]
    if len(v) < 2:
        return (0.1, 1) if log else (0, 1)
    lo, hi = np.percentile(v, q)
    if log:
        return lo / 1.15, hi * 1.15
    d = (hi - lo) or 1.0
    return lo - pad * d, hi + pad * d


def log_ticks(axis, lo, hi):
    """Plain-number ticks at 1-2-5 (decades only on a wide range), no minor labels."""
    wide = np.log10(hi / lo) > 2.2
    axis.set_major_locator(LogLocator(base=10, subs=(1.0,) if wide else (1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def density(ax, x, y, xlabel, ylabel, log=False, title=None, ratio=None, unit=""):
    """Hexbin of y against x with the 1:1 line and the summary of the change.

    ratio: True -> report y/x, False -> y - x; None -> ratio when log.
    """
    ok = np.isfinite(x) & np.isfinite(y)
    if log:
        ok &= (x > 0) & (y > 0)
    x, y = x[ok], y[ok]
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left")
    if len(x) < 5:
        ax.text(0.5, 0.5, "no matched data", transform=ax.transAxes, ha="center", color=nw.MUTED)
        return None
    lo, hi = _lims(x, y, log)
    kw = dict(gridsize=55, mincnt=1, cmap="Blues", norm=LogNorm(), linewidths=0, extent=None)
    if log:
        kw.update(xscale="log", yscale="log", extent=(np.log10(lo), np.log10(hi), np.log10(lo), np.log10(hi)))
    else:
        kw.update(extent=(lo, hi, lo, hi))
    ax.hexbin(x, y, **kw)
    ax.plot([lo, hi], [lo, hi], color=nw.MUTED, lw=0.8, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    if log:
        log_ticks(ax.xaxis, lo, hi)
        log_ticks(ax.yaxis, lo, hi)
    ratio = log if ratio is None else ratio
    with np.errstate(invalid="ignore", divide="ignore"):
        d = y / x if ratio else y - x
    p10, p50, p90, n = nw.qstats(d)
    r = np.corrcoef(np.log(x), np.log(y))[0, 1] if log else np.corrcoef(x, y)[0, 1]
    kind = "ratio" if ratio else "diff."
    fmt = ".2f" if ratio else ".4f" if abs(p50) < 0.05 and max(abs(p10), abs(p90)) < 0.05 else ".3f"
    ax.text(0.03, 0.97, f"n = {n}\nmedian {kind} {p50:{fmt}}{unit}\np10 to p90 {p10:{fmt}} to {p90:{fmt}}\nr = {r:.2f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=nw.GRID, alpha=0.9))
    return {"p10": p10, "p50": p50, "p90": p90, "n": n, "r": float(r), "kind": kind}


def hists(ax, series, xlabel, log=False, bins=60, title=None, rng=None, vline=None):
    """Step histograms (normalized) of several series: [(values, label, color)]."""
    allv = np.concatenate([np.asarray(v, float)[np.isfinite(v)] for v, _, _ in series] or [np.array([])])
    if log:
        allv = allv[allv > 0]
    ax.set_xlabel(xlabel)
    ax.set_ylabel("share of windows")
    if title:
        ax.set_title(title, loc="left")
    if len(allv) < 5:
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", color=nw.MUTED)
        return
    lo, hi = rng if rng else np.percentile(allv, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1e-6
    edges = np.logspace(np.log10(lo), np.log10(hi), bins + 1) if log else np.linspace(lo, hi, bins + 1)
    for v, label, color in series:
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        h, _ = np.histogram(v, edges)
        med = np.median(v)
        ax.stairs(h / max(len(v), 1), edges, color=color, lw=1.6,
                  label=f"{label}: median {med:.3g}, n {len(v)}")
        ax.axvline(med, color=color, lw=0.8, ls=":")
    if vline is not None:
        ax.axvline(vline, color=nw.MUTED, lw=0.8)
    if log:
        ax.set_xscale("log")
        log_ticks(ax.xaxis, lo, hi)
    ax.legend(fontsize=7.5, loc="upper left", handlelength=1.2, borderaxespad=0.2)
    ax.set_ylim(0, ax.get_ylim()[1] * (1.2 + 0.12 * len(series)))


def binned(ax, x, y, xlabel, ylabel, log=True, nbins=10, color=C_NEW, ref=None, label=None):
    """Median and interquartile band of y in quantile bins of x."""
    ok = np.isfinite(x) & np.isfinite(y)
    if log:
        ok &= x > 0
    x, y = x[ok], y[ok]
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ref is not None:
        ax.axhline(ref, color=nw.MUTED, lw=0.8)
    if len(x) < 30:
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", color=nw.MUTED)
        return
    edges = np.unique(np.percentile(x, np.linspace(0, 100, nbins + 1)))
    if len(edges) < 3:
        ax.text(0.5, 0.5, "no spread in x", transform=ax.transAxes, ha="center", color=nw.MUTED)
        return
    xc, q = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x <= b)
        if m.sum() < 5:
            continue
        xc.append(np.median(x[m]))
        q.append(np.percentile(y[m], [25, 50, 75]))
    q = np.array(q)
    ax.fill_between(xc, q[:, 0], q[:, 2], color=color, alpha=0.18, lw=0)
    ax.plot(xc, q[:, 1], color=color, lw=2, marker="o", ms=4, label=label)
    if log:
        ax.set_xscale("log")
        log_ticks(ax.xaxis, min(xc), max(xc))


def page(title, nrows, ncols, size=(13.5, 8.2)):
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    return fig, axes


def finish(fig, pdf, out, name, note=None):
    lines = 0
    if note:
        wrapped = textwrap.fill(note, int(fig.get_figwidth() * 17.5))
        lines = wrapped.count("\n") + 1
        fig.text(0.01, 0.006, wrapped, fontsize=7.5, color=nw.MUTED, va="bottom", linespacing=1.25)
    fig.tight_layout(rect=(0, 0.012 + 0.135 * lines / fig.get_figheight(), 1, 0.96))
    fig.savefig(out / f"{name}.png")
    pdf.savefig(fig)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# the pages
# --------------------------------------------------------------------------- #
def run(new_path, old_path, out, label=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    new, old = nw.load(new_path), nw.load(old_path)
    vn, vo = new.version, old.version
    label = label or Path(new_path).stem
    ia, ib = nw.match(new, old)
    f_all, converted = nw.basis_factor(new, old, ia, ib)
    both = new["retrieved"][ia] & old["retrieved"][ib]
    ia, ib = ia[both], ib[both]
    f = f_all[ia]
    basis_note = (f"Extensive {vn} values are multiplied by ambient_to_stp_factor (median {np.nanmedian(f):.2f}) "
                  f"to sit on the {vo} basis." if converted else
                  f"Extensive values of {vn} and {vo} are on the same basis (no conversion applied).")
    head = f"{label}: {vn} against {vo}"
    n_note = (f"{vn}: {int(new['retrieved'].sum())} retrieved of {new.n()} windows; {vo}: "
              f"{int(old['retrieved'].sum())} of {old.n()}; retrieved in both: {len(ia)}. {basis_note}")
    lam_s = 550.0
    lam_a = 532.0
    summary = {"label": label, "new": vn, "old": vo, "n_new": int(new["retrieved"].sum()),
               "n_old": int(old["retrieved"].sum()), "n_both": int(len(ia)), "converted": bool(converted),
               "factor_median": float(np.nanmedian(f)) if len(f) else None}

    with PdfPages(out / f"{label}_{vn}_vs_{vo}.pdf") as pdf:
        # ---- 01 state on matched windows
        fig, ax = page(f"{head}: retrieved state, windows retrieved in both", 2, 3)
        summary["rri"] = density(ax[0, 0], old["rri"][ib], new["rri"][ia], f"{vo} dry real RI", f"{vn} dry real RI",
                                 title="Real refractive index")
        summary["iri"] = density(ax[0, 1], old["iri"][ib], new["iri"][ia], f"{vo} dry imaginary RI",
                                 f"{vn} dry imaginary RI (532 nm)", log=True, title="Imaginary refractive index")
        summary["kappa"] = density(ax[0, 2], old["kappa"][ib], new["kappa"][ia], f"{vo} kappa", f"{vn} kappa",
                                   title="Hygroscopicity kappa")
        summary["ssa"] = density(ax[1, 0], old.at("ssa_dry", lam_s)[ib], new.at("ssa_dry", lam_s)[ia],
                                 f"{vo} dry SSA, modeled", f"{vn} dry SSA, modeled", title=f"Dry SSA at {lam_s:.0f} nm")
        summary["sca"] = density(ax[1, 1], old.at("sca_dry", lam_s)[ib], new.at("sca_dry", lam_s)[ia] * f,
                                 f"{vo} modeled dry scattering (Mm$^{{-1}}$)", f"{vn} modeled dry scattering (Mm$^{{-1}}$)",
                                 log=True, title=f"Dry scattering at {lam_s:.0f} nm")
        summary["abs"] = density(ax[1, 2], old.at("abs_dry", lam_a)[ib], new.at("abs_dry", lam_a)[ia] * f,
                                 f"{vo} modeled dry absorption (Mm$^{{-1}}$)", f"{vn} modeled dry absorption (Mm$^{{-1}}$)",
                                 log=True, title=f"Dry absorption at {lam_a:.0f} nm")
        finish(fig, pdf, out, "01_state_matched", n_note)

        # ---- 02 distributions
        rn, ro = new["retrieved"], old["retrieved"]
        fig, ax = page(f"{head}: distributions over all retrieved windows of each version", 2, 4)

        def two(a, key, xlabel, log=False, title=None, wl=None, rng=None):
            xn = new.at(key, wl) if wl else new[key]
            xo = old.at(key, wl) if wl else old[key]
            hists(a, [(xo[ro], vo, C_OLD), (xn[rn], vn, C_NEW)], xlabel, log=log, title=title, rng=rng)

        two(ax[0, 0], "rri", "dry real RI", title="Real refractive index")
        two(ax[0, 1], "iri", "dry imaginary RI", log=True, title="Imaginary refractive index")
        two(ax[0, 2], "kappa", "kappa", title="Kappa")
        two(ax[0, 3], "ssa_dry", "dry SSA", title=f"Dry SSA at {lam_s:.0f} nm", wl=lam_s)
        two(ax[1, 0], "ssa_amb", "ambient SSA", title=f"Ambient SSA at {lam_s:.0f} nm", wl=lam_s)
        two(ax[1, 1], "gf_ambient", "ambient growth factor", title="Ambient diameter growth factor")
        with np.errstate(invalid="ignore", divide="ignore"):
            en = new.at("sca_amb", lam_s) / new.at("sca_dry", lam_s)
            eo = old.at("sca_amb", lam_s) / old.at("sca_dry", lam_s)
        hists(ax[1, 2], [(eo[ro], vo, C_OLD), (en[rn], vn, C_NEW)], "ambient / dry modeled scattering",
              title=f"Ambient scattering enhancement, {lam_s:.0f} nm", rng=(0.9, 3.0))
        hists(ax[1, 3], [(new["iri_slope"][rn], vn, C_NEW)], "spectral slope w of the imaginary RI",
              title=f"IRI spectral slope ({vn} only)", vline=0)
        finish(fig, pdf, out, "02_distributions",
               "Each version over its own retrieved windows, so a change of the sample shows here. Dotted lines: medians.")

        # ---- 03 closure
        fig, ax = page(f"{head}: closure, modeled over measured", 2, 4)
        ws = new.measured_wavelengths("sca_meas")[:3]
        wa = new.measured_wavelengths("abs_meas")[:3]
        for j in range(3):
            for row, (wls, mk, ok_, name) in enumerate(((ws, "sca", "sca_meas", "scattering"),
                                                        (wa, "abs", "abs_meas", "absorption"))):
                a = ax[row, j]
                if j >= len(wls):
                    a.axis("off")
                    continue
                wl = wls[j]
                with np.errstate(invalid="ignore", divide="ignore"):
                    rn_ = new.at(f"{mk}_dry", wl) / new.at(ok_, wl)
                    ro_ = old.at(f"{mk}_dry", wl) / old.at(ok_, wl)
                hists(a, [(ro_[ro], f"{vo} product", C_OLD), (rn_[rn], f"{vn} product", C_NEW)],
                      "modeled / measured", title=f"Dry {name}, {wl:.0f} nm", rng=(0.4, 1.6), vline=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            hn = new.at("sca_wet", lam_s) / new["sca_hum_synth"]
            ho = old.at("sca_wet", lam_s) / old["sca_hum_synth"]
            an = new.at("sca_amb", lam_s) / new["sca_amb_synth"]
            ao = old.at("sca_amb", lam_s) / old["sca_amb_synth"]
        hists(ax[0, 3], [(ho[ro], vo, C_OLD), (hn[rn], vn, C_NEW)], "modeled / synthesized",
              title=f"Humidified scattering, {lam_s:.0f} nm", rng=(0.4, 1.6), vline=1)
        hists(ax[1, 3], [(ao[ro], vo, C_OLD), (an[rn], vn, C_NEW)], "modeled / synthesized",
              title=f"Ambient scattering, {lam_s:.0f} nm", rng=(0.4, 1.6), vline=1)
        summary["closure_sca_new"] = nw.qstats((new.at("sca_dry", lam_s) / new.at("sca_meas", lam_s))[rn])[:3]
        summary["closure_sca_old"] = nw.qstats((old.at("sca_dry", lam_s) / old.at("sca_meas", lam_s))[ro])[:3]
        finish(fig, pdf, out, "03_closure",
               f"{vo} products are the forward calculation on the archived size distribution at the retrieved CRI; "
               f"{vn} products come from the fit state, which includes the adjusted size distribution.")

        # ---- 04 PSD
        mo = nw.moments(old["psd"], old.dp_lo, old.dp_hi)
        mn = nw.moments(new["psd"], new.dp_lo, new.dp_hi)
        adj = nw.adjusted_psd(new)
        ma = nw.moments(adj, new.dp_lo, new.dp_hi) if adj is not None else None
        fig, ax = page(f"{head}: size distribution of the retrieval (windows retrieved in both)", 2, 4)
        summary["psd_N"] = density(ax[0, 0], mo["N"][ib], mn["N"][ia] * f, f"{vo} number (cm$^{{-3}}$)",
                                   f"{vn} number (cm$^{{-3}}$)", log=True, title="Archived PSD: number")
        summary["psd_V"] = density(ax[0, 1], mo["V"][ib], mn["V"][ia] * f, f"{vo} volume (µm$^3$ cm$^{{-3}}$)",
                                   f"{vn} volume (µm$^3$ cm$^{{-3}}$)", log=True, title="Archived PSD: volume")
        summary["psd_reff"] = density(ax[0, 2], mo["reff"][ib], mn["reff"][ia], f"{vo} effective radius (µm)",
                                      f"{vn} effective radius (µm)", title="Archived PSD: effective radius",
                                      ratio=True)
        if ma is not None:
            summary["reff_fit"] = density(ax[0, 3], old["reff_fit_v7"][ib], ma["reff"][ia],
                                          f"{vo} effective radius of the fit (µm)",
                                          f"{vn} effective radius, adjusted PSD (µm)",
                                          title="Fitted PSD: effective radius", ratio=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                hists(ax[1, 0], [((ma["V"] / mn["V"])[ia], f"{vn} adjusted / archived", C_NEW)],
                      "volume ratio", title="Volume added by the PSD correction", vline=1)
                hists(ax[1, 1], [((ma["reff"] / mn["reff"])[ia], f"{vn} adjusted / archived", C_NEW)],
                      "effective radius ratio", title="Effective radius change by the correction", vline=1)
            hists(ax[1, 2], [(old["psd_scale_v7"][ib], f"{vo} fitted PSD scale", C_OLD),
                             (new["psd_amp"][ia], f"{vn} correction amplitude", C_NEW)],
                  "factor", title="Size of the PSD adjustment", vline=1)
        else:
            for a in (ax[0, 3], ax[1, 0], ax[1, 1], ax[1, 2]):
                a.axis("off")
        a = ax[1, 3]
        dv = lambda psd, dp: np.nanmedian(psd, axis=0) * np.pi / 6 * dp ** 3  # noqa: E731
        a.plot(old.dp, dv(old["psd"][ib], old.dp), color=C_OLD, lw=1.8, label=f"{vo} archived")
        a.plot(new.dp, dv(new["psd"][ia] * f[:, None], new.dp), color=C_NEW, lw=1.8, ls="--", label=f"{vn} archived")
        if adj is not None:
            a.plot(new.dp, dv(adj[ia] * f[:, None], new.dp), color=C_THIRD, lw=1.8, label=f"{vn} adjusted (fit state)")
        a.set_xscale("log")
        a.set_xlabel("diameter (µm)")
        a.set_ylabel("dV/dlogD (µm$^3$ cm$^{-3}$)")
        a.set_title("Median volume distribution", loc="left")
        a.legend(fontsize=7.5)
        finish(fig, pdf, out, "04_size_distribution",
               "Moments over the whole retrieval grid, before the impactor weighting. " + basis_note)

        # ---- 05 per flight
        fig, ax = page(f"{head}: per-flight medians (bars: interquartile range)", 4, 1, size=(13.5, 9.5))
        dates = sorted(set(new.dates) | set(old.dates))
        xpos = {d: i for i, d in enumerate(dates)}
        rows = (("rri", None, "dry real RI", False), ("iri", None, "dry imaginary RI", True),
                ("kappa", None, "kappa", False), ("ssa_dry", lam_s, f"dry SSA, {lam_s:.0f} nm", False))
        for a, (key, wl, ylabel, log) in zip(ax[:, 0], rows):
            for w, col, dx, name in ((old, C_OLD, -0.17, vo), (new, C_NEW, 0.17, vn)):
                v = w.at(key, wl) if wl else w[key]
                xs, q = [], []
                for fi in np.unique(w["flight"]):
                    m = (w["flight"] == fi) & w["retrieved"] & np.isfinite(v)
                    if m.sum() < 5:
                        continue
                    xs.append(xpos[w.dates[fi]] + dx)
                    q.append(np.percentile(v[m], [25, 50, 75]))
                if not q:
                    continue
                q = np.array(q)
                a.vlines(xs, q[:, 0], q[:, 2], color=col, lw=1.4, alpha=0.6)
                a.plot(xs, q[:, 1], "o", color=col, ms=4, label=name)
            a.set_ylabel(ylabel)
            if log:
                a.set_yscale("log")
            a.set_xticks(range(len(dates)))
            a.set_xticklabels([])
            a.set_xlim(-0.7, len(dates) - 0.3)
        ax[0, 0].legend(ncol=2, fontsize=8, loc="upper right")
        step = max(1, len(dates) // 40)
        ax[-1, 0].set_xticks(range(0, len(dates), step))
        ax[-1, 0].set_xticklabels([d[5:] if len(d) >= 10 else d for d in dates[::step]], rotation=90, fontsize=7)
        ax[-1, 0].set_xlabel("flight date")
        finish(fig, pdf, out, "05_per_flight", "Flights with at least 5 retrieved windows in a version.")

        # ---- 06 uncertainties
        fig, ax = page(f"{head}: reported 1-sigma uncertainties", 1, 4, size=(13.5, 4.6))
        two = lambda a, vals, xlabel, title, log=False: hists(  # noqa: E731
            a, [(vals[0][ro], vo, C_OLD), (vals[1][rn], vn, C_NEW)], xlabel, title=title, log=log)
        two(ax[0, 0], (old["u_rri"], new["u_rri"]), "sigma of real RI", "Real refractive index")
        with np.errstate(invalid="ignore", divide="ignore"):
            two(ax[0, 1], (old["u_iri"] / old["iri"], new["u_iri"] / new["iri"]), "sigma / value",
                "Imaginary refractive index (relative)", log=True)
        two(ax[0, 2], (old["u_kappa"], new["u_kappa"]), "sigma of kappa", "Kappa", log=True)
        two(ax[0, 3], (old.at("u_ssa_dry", lam_s), new.at("u_ssa_dry", lam_s)), "sigma of dry SSA",
            f"Dry SSA at {lam_s:.0f} nm", log=True)
        summary["u_iri_rel"] = [float(np.nanmedian((old["u_iri"] / old["iri"])[ro])),
                                float(np.nanmedian((new["u_iri"] / new["iri"])[rn]))]
        summary["u_kappa"] = [float(np.nanmedian(old["u_kappa"][ro])), float(np.nanmedian(new["u_kappa"][rn]))]
        finish(fig, pdf, out, "06_uncertainties")

        # ---- 07 change against conditions
        fig, ax = page(f"{head}: where the change sits (median and interquartile band, matched windows)", 2, 4)
        with np.errstate(invalid="ignore", divide="ignore"):
            r_iri = new["iri"][ia] / old["iri"][ib]
        d_k = new["kappa"][ia] - old["kappa"][ib]
        xs = ((new.at("sca_meas", lam_s)[ia], f"measured dry scattering, {lam_s:.0f} nm (Mm$^{{-1}}$)", True),
              (new["alt"][ia] / 1000.0, "altitude (km)", False),
              (new["coarse_frac"][ia], "coarse share of scattering", True),
              (new["psd_amp"][ia], f"{vn} PSD correction amplitude", True))
        for j, (x, xl, lg) in enumerate(xs):
            binned(ax[0, j], x, r_iri, xl, f"imaginary RI, {vn} / {vo}", log=lg, ref=1.0)
            binned(ax[1, j], x, d_k, xl, f"kappa, {vn} minus {vo}", log=lg, ref=0.0)
        ax[0, 0].set_title("Against aerosol loading", loc="left")
        ax[0, 1].set_title("Against altitude", loc="left")
        ax[0, 2].set_title("Against coarse share", loc="left")
        ax[0, 3].set_title("Against PSD correction", loc="left")
        finish(fig, pdf, out, "07_change_vs_conditions", "Ten quantile bins of the x variable.")

    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=float)
    print(f"{label}: {len(ia)} matched retrieved windows; pages in {out}")
    return summary


def collect(dirs, out):
    """Cross-campaign page and markdown table from the summary.json files."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    S = [json.load(open(Path(d) / "summary.json")) for d in dirs if (Path(d) / "summary.json").exists()]
    if not S:
        raise SystemExit("no summary.json found")
    vn, vo = S[0]["new"], S[0]["old"]
    panels = (("rri", "real RI, difference", 0.0), ("iri", "imaginary RI, ratio", 1.0),
              ("kappa", "kappa, difference", 0.0), ("ssa", "dry SSA 550 nm, difference", 0.0),
              ("sca", "modeled dry scattering, ratio", 1.0), ("abs", "modeled dry absorption, ratio", 1.0))
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 0.42 * len(S) + 2.2), sharey=True)
    fig.suptitle(f"{vn} against {vo} on the windows retrieved in both: median and p10 to p90 of the change",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    y = np.arange(len(S))[::-1]
    for a, (key, title, ref) in zip(axes, panels):
        for yi, s in zip(y, S):
            q = s.get(key)
            if not q:
                continue
            a.hlines(yi, q["p10"], q["p90"], color=C_NEW, lw=2, alpha=0.45)
            a.plot(q["p50"], yi, "o", color=C_NEW, ms=6)
            a.annotate(f"{q['p50']:.3f}" if abs(ref) < 0.5 else f"{q['p50']:.2f}", (q["p50"], yi),
                       textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5)
        a.axvline(ref, color=nw.MUTED, lw=0.8)
        a.locator_params(axis="x", nbins=4)
        a.set_title(title, loc="left", fontsize=9)
        a.set_ylim(-0.6, len(S) - 0.3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([s["label"] for s in S], fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / f"00_all_campaigns_{vn}_vs_{vo}.png")
    fig.savefig(out / f"00_all_campaigns_{vn}_vs_{vo}.pdf")
    plt.close(fig)

    def cell(s, key, fmt):
        q = s.get(key)
        return "n/a" if not q else f"{q['p50']:{fmt}} ({q['p10']:{fmt}} to {q['p90']:{fmt}})"
    lines = [f"# {vn} against {vo}: change on the windows retrieved in both", "",
             "Median (p10 to p90) of the change per window. RRI, kappa and SSA are differences; IRI, scattering "
             "and absorption are ratios. Extensive values are compared on the basis of the older file.", "",
             f"| file | retrieved {vn} | retrieved {vo} | in both | RRI diff. | IRI ratio | kappa diff. | "
             "dry SSA diff. | dry scattering ratio | dry absorption ratio |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in S:
        lines.append(f"| {s['label']} | {s['n_new']} | {s['n_old']} | {s['n_both']} | {cell(s, 'rri', '+.4f')} | "
                     f"{cell(s, 'iri', '.2f')} | {cell(s, 'kappa', '+.4f')} | {cell(s, 'ssa', '+.4f')} | "
                     f"{cell(s, 'sca', '.2f')} | {cell(s, 'abs', '.2f')} |")
    (out / f"{vn}_vs_{vo}_summary.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}/00_all_campaigns_{vn}_vs_{vo}.png and {vn}_vs_{vo}_summary.md")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", help="NEW.nc OLD.nc, or with --collect the per-file directories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args(argv)
    if a.collect:
        collect(a.files, a.out)
    else:
        if len(a.files) != 2:
            ap.error("give NEW.nc and OLD.nc")
        run(a.files[0], a.files[1], a.out, a.label)


if __name__ == "__main__":
    main()
