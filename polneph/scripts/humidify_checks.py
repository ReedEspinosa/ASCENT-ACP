"""Campaign checks of the humidified states and of the cycles admitted above 40% chamber RH
(ERROR_MODEL.md Sect. 6.1g).

1. Fit quality and products by chamber-RH class.
2. Independent test of the water correction: the PI-Neph scattering at the chamber RH over the
   LARGE dry TSI scattering should rise with chamber RH; the dry-state (20% RH) scattering over
   the same TSI should not. Only the trend matters (level and truncation differ).
3. kappa statistics, with and without the nephelometer size cut.

python scripts/humidify_checks.py run_v9
"""
import collections
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polneph import ingest, sampling  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "output"
RH_BINS = ((0, 20), (20, 40), (40, 50), (50, 60), (60, 101))


def load(run):
    rows = collections.defaultdict(list)
    for f in sorted((OUT / run).glob("seac4rs_2013????.npz")):
        day = f.stem.split("_")[1]
        hf = f.with_name("hum_" + f.name)
        if day == "20130808" or not hf.exists():
            continue
        z, h = np.load(f, allow_pickle=True), np.load(hf, allow_pickle=True)
        if "t_start" not in z.files or z["x"].ndim < 2 or z["t_start"].size == 0:
            continue
        nm = list(z["names"])
        n = z["t_start"].size
        opt = ingest.read_large_optical(day)
        t = opt["UTC_mid"]
        tsi = opt["Sc550_total"] * ingest.PI_NEPH_PER_LARGE
        lag = z["lag"] if "lag" in z.files else np.full(n, 24.0)
        tsi_c = np.array([sampling._window_mean(t, tsi, a + l - sampling.TAU_CH, b + l)
                          for a, b, l in zip(z["t_start"], z["t_end"], lag)])
        with np.errstate(divide="ignore", invalid="ignore"):
            f_large = np.where(opt["Sc550_total"] > 3, opt["Sc550_total_amb"] / opt["Sc550_total"], np.nan)
        rows["f_amb_large"] += [sampling._window_mean(t, f_large, a + l - sampling.TAU_CH, b + l)
                                for a, b, l in zip(z["t_start"], z["t_end"], lag)]
        rows["day"] += [day] * n
        for k, v in (("rh", z["RH"]), ("chi", z["chi2n"]), ("mr", z["x"][:, nm.index("mr:g532")]),
                     ("smr", z["sigma"][:, nm.index("mr:g532")]), ("bsca", z["b_sca:g532"]),
                     ("ssa", z["ssa:g532"]), ("tsi", tsi_c), ("kappa", h["kappa"]), ("skappa", h["sig_kappa"]),
                     ("knocut", h["kappa_nocut"]), ("f", h["f_meas"]), ("mr_dry", h["mr_dry"][:, 1]),
                     ("bsca_dry", h["b_sca_dry"][:, 1]), ("ssa_dry", h["ssa_dry"][:, 1]),
                     ("bsca_wet", h["b_sca_wet"][:, 1]), ("bsca_amb", h["b_sca_ambient"][:, 1]),
                     ("sbsca_dry", h["sig_b_sca_dry"][:, 1]), ("sbsca", z["sig_b_sca:g532"]),
                     ("rh_amb", h["rh_ambient"]), ("flag", h["water_flag"]), ("src", h["kappa_source"]),
                     ("gf_dry", h["gf_dry"]), ("gf_amb", h["gf_ambient"])):
            rows[k] += list(v)
    return {k: np.array(v) for k, v in rows.items()}


def q(x, p=(10, 50, 90)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return "   nan" if x.size == 0 else " / ".join(f"{v:+.3f}" for v in np.percentile(x, p))


def main(run):
    d = load(run)
    n = d["rh"].size
    print(f"{run}: {n} cycles (0808 excluded); kappa source {dict(collections.Counter(d['src']))}")
    print(f"ambient RH valid in {np.isfinite(d['rh_amb']).mean():.3f} of cycles; water flag set in "
          f"{(d['flag'] == 1).mean():.3f}")
    print("\nby chamber RH:")
    print(f"{'RH':>8} {'n':>5} {'chi2n':>6} {'mr':>6} {'mr_dry':>6} {'s_mr':>6} {'kappa':>6} {'f_meas':>6} "
          f"{'gf_dry':>6} {'b/TSI':>6} {'b_dry/TSI':>9} {'flag':>5}")
    for lo, hi in RH_BINS:
        s = (d["rh"] >= lo) & (d["rh"] < hi)
        if s.sum() < 5:
            continue
        m = lambda k: np.nanmedian(d[k][s])  # noqa: E731
        print(f"{lo:3d}-{hi:<4d} {s.sum():5d} {m('chi'):6.2f} {m('mr'):6.3f} {m('mr_dry'):6.3f} {m('smr'):6.3f} "
              f"{m('kappa'):6.3f} {m('f'):6.3f} {m('gf_dry'):6.3f} {np.nanmedian(d['bsca'][s] / d['tsi'][s]):6.3f} "
              f"{np.nanmedian(d['bsca_dry'][s] / d['tsi'][s]):9.3f} {(d['flag'][s] == 1).mean():5.2f}")
    ok = np.isfinite(d["kappa"]) & np.isfinite(d["tsi"]) & (d["tsi"] > 0)
    for name, s in (("all", ok), ("kappa > 0.1", ok & (d["kappa"] > 0.1))):
        if s.sum() < 30:
            continue
        r0 = spearmanr(d["rh"][s], np.log(d["bsca"][s] / d["tsi"][s]))[0]
        r1 = spearmanr(d["rh"][s], np.log(d["bsca_dry"][s] / d["tsi"][s]))[0]
        # slope of ln(ratio) per 10% RH, flight means removed
        def slope(y):
            xs, ys = [], []
            for day in np.unique(d["day"][s]):
                k = s & (d["day"] == day)
                if k.sum() >= 20:
                    xs.append(d["rh"][k] - d["rh"][k].mean())
                    ys.append(y[k] - y[k].mean())
            xs, ys = np.concatenate(xs), np.concatenate(ys)
            return 10 * (xs @ ys) / (xs @ xs)
        print(f"\nwater-correction test ({name}, n={s.sum()}): Spearman of chamber RH with ln(b_sca/TSI_dry) "
              f"{r0:+.2f}, with ln(b_sca_dry/TSI_dry) {r1:+.2f}; within-flight slope per 10% RH "
              f"{slope(np.log(d['bsca'] / d['tsi'])):+.4f} -> {slope(np.log(d['bsca_dry'] / d['tsi'])):+.4f}")
        print(f"   mr vs chamber RH: Spearman {spearmanr(d['rh'][s], d['mr'][s])[0]:+.2f} (chamber state), "
              f"{spearmanr(d['rh'][s], d['mr_dry'][s])[0]:+.2f} (dry state); within-flight slope per 10% RH "
              f"{slope(d['mr']):+.4f} -> {slope(d['mr_dry']):+.4f}")
    print(f"\nkappa p10 / p50 / p90: {q(d['kappa'])};  sigma(kappa): {q(d['skappa'])}")
    print(f"kappa - kappa_nocut: {q(d['kappa'] - d['knocut'])}")
    print(f"f(RH) measured: {q(d['f'])}")
    print(f"b_sca(532) dry / chamber: {q(d['bsca_dry'] / d['bsca'])};  wet / dry: {q(d['bsca_wet'] / d['bsca_dry'])};  "
          f"ambient / dry: {q(d['bsca_amb'] / d['bsca_dry'])}")
    print(f"relative sigma of b_sca(532): chamber {q(d['sbsca'] / d['bsca'])}, dry {q(d['sbsca_dry'] / d['bsca_dry'])}")
    print(f"SSA(532) dry - chamber: {q(d['ssa_dry'] - d['ssa'])};  mr dry - chamber: {q(d['mr_dry'] - d['mr'])}")
    # pipeline check: ambient / dry scattering against LARGE's own ambient product (same gamma; LARGE uses
    # the gamma power law from its dry nephelometer RH, POLARA the kappa model from 20% RH)
    ours, large = d["bsca_amb"] / d["bsca_dry"], d["f_amb_large"]
    s = np.isfinite(ours) & np.isfinite(large) & (large > 0)
    if s.sum() > 30:
        print(f"ambient / dry scattering, POLARA 532 nm over LARGE 550 nm (n={s.sum()}): ratio {q(ours[s] / large[s])}; "
              f"Spearman {spearmanr(ours[s], large[s])[0]:+.2f}; for ambient RH > 60%: "
              f"{q((ours / large)[s & (d['rh_amb'] > 60)])}")
    print("\nper flight: n, kappa median, f median, chamber RH median")
    for day in np.unique(d["day"]):
        k = d["day"] == day
        print(f"  {day} {k.sum():4d} {np.nanmedian(d['kappa'][k]):+.3f} {np.nanmedian(d['f'][k]):.3f} {np.nanmedian(d['rh'][k]):5.1f}")


if __name__ == "__main__":
    main(sys.argv[1])
