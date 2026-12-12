"""Closure check (not a constraint): retrieved mr(532) vs an AMS volume-mixing RI.

Per cycle, mean AMS PM1 composition over the cycle (ASCENT V8 /observations,
values <= -777 masked: LLOD/ULOD flags survive the merge, ISSUES.md), mixed by
volume:
  ammonium sulfate  rho 1.77, n 1.527;  ammonium nitrate  rho 1.72, n 1.554;
  ammonium chloride rho 1.53, n 1.642;  BC (SP2)          rho 1.8,  n 1.95;
  OA: density from O:C, H:C (Kuwata et al. 2012); n_OA bracketed 1.45 / 1.50 / 1.55.
Ammonium goes to sulfate first ((NH4)2SO4, then NH4HSO4 n 1.473, then H2SO4
n 1.43 as it runs out), then nitrate, then chloride. Reports offsets and correlation per flight and pooled.

Usage: python mr_vs_ams.py [run_dir]
"""
import sys
from pathlib import Path

import netCDF4
import numpy as np
from scipy.stats import pearsonr, spearmanr

ASC = "/Users/wrespino/Synced/ACMAP_Meloe/SuborbitalDataSets/SEAC4RS/isara_output/ISARA_SEAC4RS_2013_submicron_60s_V8.nc"
OUT = Path(__file__).resolve().parents[1] / "output"
N_OA = (1.45, 1.50, 1.55)


def _get(d, name, fi):
    v = np.ma.filled(d[f"observations/aerosol_composition/{name}"][fi, :].astype(float), np.nan)
    v[v <= -777] = np.nan
    return v


def main(run):
    d = netCDF4.Dataset(ASC)
    ids = [str(s) for s in d["flight_id"][:]]
    rows = []
    for f in sorted((OUT / run).glob("seac4rs_2013*.npz")):
        day = f.stem.split("_")[1]
        if day == "20130808" or not any(s.startswith(day) for s in ids):
            continue
        z = np.load(f)
        if "t_start" not in z.files or z["x"].ndim < 2:
            continue
        nm = list(z["names"])
        fi = [i for i, s in enumerate(ids) if s.startswith(day)][0]
        sp = {k: _get(d, k, fi) for k in ("OA_lt_1um_AMS_60s", "Sulfate_lt_1um_AMS_60s", "Ammonium_lt_1um_AMS_60s",
                                          "Nitrate_lt_1um_AMS_60s", "Chloride_lt_1um_AMS_60s", "O_C_lt_1um_AMS_60s",
                                          "H_C_lt_1um_AMS_60s", "f60_lt_1um_AMS_60s", "f44_lt_1um_AMS_60s")}
        # V8 long_names swap ammonium/nitrate descriptions; the variable names follow the AMS file order
        bc = _get(d, "BC_mass_90_550_nm_HDSP2", fi) * 1e-3
        for k in range(z["t_start"].size):
            a, b = int(z["t_start"][k]), int(np.ceil(z["t_end"][k])) + 1
            if b > 86400:
                continue
            m = {key: np.nanmean(v[a:b]) if np.isfinite(v[a:b]).any() else np.nan for key, v in sp.items()}
            bcm = np.nanmean(bc[a:b]) if np.isfinite(bc[a:b]).any() else 0.0
            if not all(np.isfinite(m[x]) for x in ("OA_lt_1um_AMS_60s", "Sulfate_lt_1um_AMS_60s")):
                continue
            oa, so4 = max(m["OA_lt_1um_AMS_60s"], 0), max(m["Sulfate_lt_1um_AMS_60s"], 0)
            nh4 = max(np.nan_to_num(m["Ammonium_lt_1um_AMS_60s"]), 0)
            no3 = max(np.nan_to_num(m["Nitrate_lt_1um_AMS_60s"]), 0)
            chl = max(np.nan_to_num(m["Chloride_lt_1um_AMS_60s"]), 0)
            tot = oa + so4 + nh4 + no3 + chl + bcm
            if tot < 1.0:
                continue
            # sulfate: (NH4)2SO4, then NH4HSO4, then H2SO4 as ammonium runs out (AMS NH4 balance ~0.7)
            need_as, need_abs = so4 * 36 / 96, so4 * 18 / 96
            if nh4 >= need_as:
                f_as, f_abs = 1.0, 0.0
            elif nh4 >= need_abs:
                f_as = (nh4 - need_abs) / (need_as - need_abs)
                f_abs = 1.0 - f_as
            else:
                f_as, f_abs = 0.0, nh4 / need_abs
            f_sa = 1.0 - f_as - f_abs
            as_m = f_as * so4 * 132 / 96
            abs_m = f_abs * so4 * 115 / 96
            sa_m = f_sa * so4 * 98 / 96
            nh4_left = max(nh4 - (f_as * need_as + f_abs * need_abs), 0.0)
            nh4_an = min(nh4_left, no3 * 18 / 62)
            an_m = no3 + nh4_an
            cl_m = chl + min(nh4_left - nh4_an, chl * 18 / 35.5)
            oc = m["O_C_lt_1um_AMS_60s"] if np.isfinite(m["O_C_lt_1um_AMS_60s"]) else 0.5
            hc = m["H_C_lt_1um_AMS_60s"] if np.isfinite(m["H_C_lt_1um_AMS_60s"]) else 1.6
            rho_oa = (12 + hc + 16 * oc) / (7 + 5 * hc + 4.15 * oc)
            vols = dict(AS=as_m / 1.77, ABS=abs_m / 1.78, SA=sa_m / 1.83, AN=an_m / 1.72, CL=cl_m / 1.53,
                        BC=bcm / 1.8, OA=oa / rho_oa)
            vt = sum(vols.values())
            n_inorg = (vols["AS"] * 1.527 + vols["ABS"] * 1.473 + vols["SA"] * 1.43 + vols["AN"] * 1.554
                       + vols["CL"] * 1.642 + vols["BC"] * 1.95) / vt
            nmix = [n_inorg + vols["OA"] / vt * no for no in N_OA]
            rows.append((day, z["x"][k, nm.index("mr:g532")], z["sigma"][k, nm.index("mr:g532")],
                         *nmix, vols["OA"] / vt, oc, tot, m["f60_lt_1um_AMS_60s"], m["f44_lt_1um_AMS_60s"],
                         np.log(z["bsca532_meas"][k]), z["sph:fine"][k], vols["BC"] / vt))
    day = np.array([r[0] for r in rows])
    R = np.array([r[1:] for r in rows], float)
    mr, sig, n45, n50, n55, foa, oc = R[:, 0], R[:, 1], R[:, 2], R[:, 3], R[:, 4], R[:, 5], R[:, 6]
    print(f"{run}: {len(R)} cycles with AMS (PM1 >= 1 ug/m3)")
    print(f"median mr532 {np.median(mr):.3f}; AMS mix n (n_OA 1.45/1.50/1.55): "
          f"{np.median(n45):.3f}/{np.median(n50):.3f}/{np.median(n55):.3f}; OA volume fraction {np.median(foa):.2f}; "
          f"O:C {np.nanmedian(oc):.2f}")
    print(f"pooled r(mr, n_AMS@1.50) {pearsonr(mr, n50)[0]:+.2f}, rho {spearmanr(mr, n50)[0]:+.2f}; "
          f"r(mr, OA frac) {pearsonr(mr, foa)[0]:+.2f}; r(mr, O:C) {pearsonr(mr[np.isfinite(oc)], oc[np.isfinite(oc)])[0]:+.2f}")
    # n_OA that would make the medians agree
    n_inorg_part = n50 - foa * 1.50
    need = (mr - n_inorg_part) / np.where(foa > 0.2, foa, np.nan)
    print(f"implied n_OA to close (cycles with OA frac > 0.2): median {np.nanmedian(need):.3f} "
          f"(p16-p84 {np.nanpercentile(need, 16):.3f}-{np.nanpercentile(need, 84):.3f})")
    f60, f44, lb, sphf, fbc = R[:, 8], R[:, 9], R[:, 10], R[:, 11], R[:, 12]
    print("BC volume fraction (SP2 90-550 nm / AMS+BC) percentiles 10/50/90:",
          np.round(np.nanpercentile(fbc, [10, 50, 90]), 4))
    # within-flight: deviations from each flight's median
    dev = {}
    for name, v in (("mr", mr), ("f_BC", fbc), ("f60", f60), ("f44", f44), ("OAfrac", foa), ("n_AMS", n50), ("ln bsca", lb),
                    ("SPHf", sphf)):
        w = v.copy()
        for dd in np.unique(day):
            s_ = day == dd
            w[s_] = v[s_] - np.nanmedian(v[s_])
        dev[name] = w
    print("within-flight Spearman with mr:", " ".join(
        f"{k} {spearmanr(dev['mr'], dev[k], nan_policy='omit')[0]:+.2f}" for k in dev if k != "mr"))
    print("f60 percentiles 10/50/90:", np.round(np.nanpercentile(f60, [10, 50, 90]), 4))
    hi = f60 > 0.006
    print(f"cycles with f60 > 0.006 (BB-influenced, background ~0.003): {hi.sum()}; mr {np.median(mr[hi]):.3f} vs {np.median(mr[~hi]):.3f}; "
          f"offset vs n_AMS {np.median(mr[hi] - n50[hi]):+.3f} vs {np.median(mr[~hi] - n50[~hi]):+.3f}; "
          f"f_BC {np.nanmedian(fbc[hi]):.4f} vs {np.nanmedian(fbc[~hi]):.4f}")
    print(f"pooled Spearman mr vs f_BC {spearmanr(mr, fbc, nan_policy='omit')[0]:+.2f}; "
          f"offset vs f_BC {spearmanr(mr - n50, fbc, nan_policy='omit')[0]:+.2f}")
    for lo_, hi_ in ((0, 0.005), (0.005, 0.01), (0.01, 0.02), (0.02, 1)):
        s_ = (fbc >= lo_) & (fbc < hi_)
        print(f"  f_BC [{lo_:.3f},{hi_:.3f}): n {s_.sum():4d} mr {np.median(mr[s_]):.3f} offset {np.median(mr[s_] - n50[s_]):+.3f} "
              f"SPHf {np.median(sphf[s_]):.2f}")
    print(f"{'flight':>9} {'n':>4} {'mr':>6} {'n_AMS':>6} {'d':>7} {'r':>6} {'OAfrac':>6}")
    for dd in np.unique(day):
        s = day == dd
        r = pearsonr(mr[s], n50[s])[0] if s.sum() > 10 and np.std(n50[s]) > 0 else np.nan
        print(f"{dd:>9} {s.sum():4d} {np.median(mr[s]):6.3f} {np.median(n50[s]):6.3f} "
              f"{np.median(mr[s] - n50[s]):+7.3f} {r:+6.2f} {np.median(foa[s]):6.2f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "run_v5")
