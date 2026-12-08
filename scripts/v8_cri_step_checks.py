"""Check behind V8_CHANGES_SPEC.md Sect. 3.4, Q1: does the covariance used in
the CRI step matter at the fixed point of the alternation?

Read-only, any ISARA netCDF. Emulates the V8 alternation with a flat IRI
(w = 0): the state step fits (ln scale, hinged slope) to the scattering
channels under S_meas with near-flat priors; the CRI step is a grid
posterior over (RRI, IRI) on the adjusted PSD, run twice, with S_meas only
and with S_meas + the unfitted (R3) PSD modes. Estimators as production:
posterior-mean RRI, continuous posterior-median IRI, quadrature weights.
The RRI grid is thinned to 4 nodes and every 30th window is used, for speed.

Run:  python scripts/v8_cri_step_checks.py FILE.nc [FILE.nc ...]
      (no argument: the two SEAC4RS V6 files; ~3 min per file)
"""
import json
import os
import sys

import numpy as np
import netCDF4 as nc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from ASCENT_ACP import uncertainty_propagation as up, sizing_correction as szc, uncertainty_models as um, isara_bridge
from ASCENT_ACP.config import PipelineConfig
from fit_state_checks import retrieved_windows, A, DEFAULT  # noqa: E402
D0, EVERY, NIT = 0.2, 30, 4
RG = np.array([1.47, 1.50, 1.53, 1.56])

def run(path):
    d = nc.Dataset(path); cfg = PipelineConfig._from_dict(json.loads(d.config_json))
    up._import_sphere_optics(cfg.paths.isara_code_dir); wo = d['windowed/observations']
    SW, AW = list(cfg.channels.dry_wvl_sca), list(cfg.channels.dry_wvl_abs); WV = sorted(set(SW) | set(AW))
    wl = [int(round(w)) for w in A(d['wavelength'])]; isw, iaw = [wl.index(w) for w in SW], [wl.index(w) for w in AW]
    ns, na = len(SW), len(AW)
    full = np.asarray(isara_bridge._cri_grid(cfg), float)
    IG = np.unique(full[:, 1]); IG = IG[IG <= 0.030 + 1e-9]
    cand = [(r, i) for r in RG for i in IG]
    lsig = cfg.isara.sizing_residual_lnd; nsig = cfg.isara.n_scale_sigma
    pp = (cfg.psd.impactor_d50_aero_um, cfg.psd.impactor_gsd, cfg.psd.impactor_rho_gcm3)
    regime = cfg.isara.neph_regime or ('pm1' if pp[0] > 0 else 'pm10')
    dpl, dpg_all, dpu, pen = (A(wo[k]) for k in ('dp_lower', 'dp_mid', 'dp_upper', 'impactor_penetration'))
    mask = np.array([str(s) == cfg.psd.optical_instrument_tag for s in wo['psd_instrument'][:]])
    st = szc.build_state(cfg.paths.isara_code_dir, dpl, dpg_all, dpu, mask, cfg.psd.optical_lambda_nm, cfg.psd.optical_cal_ri, cand)
    fr = retrieved_windows(d); counts = fr.groupby('flight').size()
    flights = sorted(counts[counts >= 40].sort_values(ascending=False).index[:16])
    Pinv = np.diag([1 / 2.0 ** 2, 1 / 5.0 ** 2])
    # quadrature cell widths
    def widths(g):
        e = np.r_[g[0], (g[1:] + g[:-1]) / 2, g[-1]]; return np.diff(e)
    wI, wR = widths(IG), widths(RG)
    out = {'S': [], 'R3': []}; meta = []
    for f in flights:
        g = fr[fr.flight == f].sort_values('sec')
        psd, scm, abm = A(wo['dndlogdp'][f]), A(wo['scattering_dry_measured'][f]), A(wo['absorption_measured'][f])
        for j, (_, r) in enumerate(g.iterrows()):
            if j % EVERY: continue
            s_ = int(round(r.sec)); raw = psd[s_]; fin = np.isfinite(raw) & (dpg_all > 0)
            ym, ya = scm[s_, isw], abm[s_, iaw]
            if fin.sum() < 10 or not np.all(np.isfinite(ym)) or np.any(ym <= 0) or not np.all(np.isfinite(ya)): continue
            cols = np.where(fin)[0]; dpn = dpg_all[fin]; opt = mask[fin]; y_all = np.r_[ym, ya]
            def psd_k(k, a, s):
                dp, dn = szc.apply(st, k, dpn, (raw * pen)[fin], cols=cols)
                return dp, dn * np.exp(a) * np.where(opt & (dpn > D0), (dpn / D0) ** s, 1.0)
            def fwd(k, a, s):
                dp, dn = psd_k(k, a, s); c = up._coeffs(dp, dn, cand[k][0], cand[k][1], WV)
                return np.array([c[w][0] for w in SW] + [c[w][1] for w in AW])
            def nearest(rri, iri):
                return int(np.argmin(((np.array(cand)[:, 0] - rri) / 0.03) ** 2 + ((np.array(cand)[:, 1] - iri) / max(iri, 1e-4)) ** 2))
            for kind in ('S', 'R3'):
                rri, iri, a, s = 1.52, 0.005, 0.0, 0.0; hist = []
                for it in range(NIT):
                    k0 = nearest(rri, iri)
                    dp0, dn0 = psd_k(k0, a, s)
                    rawc = szc.apply(st, k0, dpn, raw[fin], cols=cols)[1]
                    S, D = up.cov_parts(dp0, dn0, rawc * np.exp(a) * np.where(opt & (dpn > D0), (dpn / D0) ** s, 1.0), pp,
                                        dict(zip(SW, ym)), dict(zip(AW, ya)), SW, AW, WV, float(cfg.window.window_s), regime,
                                        ref_cri=cand[k0], lnd_sigma=lsig, n_scale_sigma=nsig)
                    Ss = S[:ns, :ns]
                    # ---- state step: scale + hinged slope on scattering, S_meas
                    for _ in range(10):
                        y = fwd(k0, a, s)[:ns]
                        J = np.array([(fwd(k0, a + .01, s)[:ns] - fwd(k0, a - .01, s)[:ns]) / .02,
                                      (fwd(k0, a, s + .02)[:ns] - fwd(k0, a, s - .02)[:ns]) / .04])
                        Ni = np.linalg.inv(Ss)
                        step = np.clip(np.linalg.solve(J @ Ni @ J.T + Pinv, J @ Ni @ (ym - y) - Pinv @ np.array([a, s])), -0.7, 0.7)
                        a, s = a + step[0], s + step[1]
                        if np.max(np.abs(step)) < 1e-4: break
                    # ---- CRI step on the adjusted PSD
                    Dr = np.delete(D, 1, axis=0)
                    C = S + (Dr.T @ Dr if kind == 'R3' else 0)
                    Ci = np.linalg.inv(C)
                    Y = np.array([fwd(k, a, s) for k in range(len(cand))]); rr = Y - y_all
                    chi = np.einsum('ki,ij,kj->k', rr, Ci, rr).reshape(len(RG), len(IG))
                    W = np.exp(-0.5 * (chi - chi.min())) * wR[:, None] * wI[None, :]; W /= W.sum()
                    rri_new = float((W.sum(1) * RG).sum())
                    pI = W.sum(0); cdf = np.cumsum(pI); edges = np.r_[IG[0], (IG[1:] + IG[:-1]) / 2, IG[-1]]
                    cdf0 = np.r_[0, cdf]; iri_new = float(np.interp(0.5, cdf0, edges))
                    hist.append((rri_new, iri_new, a, s)); rri, iri = rri_new, iri_new
                kf = nearest(rri, iri); yf = fwd(kf, a, s)
                out[kind].append(dict(rri=rri, iri=iri, a=a, s=s, sca=np.log(yf[:ns] / ym), absr=yf[ns:] / np.where(ya != 0, ya, np.nan),
                                      d_last=abs(hist[-1][1] - hist[-2][1]) / max(hist[-1][1], 1e-6), iri_grid=cand[kf][1],
                                      sd_iri=float(np.sqrt((pI * (edges[:-1] / 2 + edges[1:] / 2 - (pI * (edges[:-1] / 2 + edges[1:] / 2)).sum()) ** 2).sum()))))
            meta.append((ya[min(1, na - 1)], ym[len(SW) // 2]))
    d.close()
    n = len(meta); ab = np.array([m[0] for m in meta]); ssa_proxy = ab / (ab + np.array([m[1] for m in meta]))
    g = lambda kind, key: np.array([o[key] for o in out[kind]])
    print(f'\n===== {os.path.basename(path)}: {n} windows, {NIT} alternations, IRI grid {len(IG)} points, RRI grid {list(RG)}')
    for kind, lab in (('S', 'S_meas only      '), ('R3', 'S_meas + R3 modes')):
        print(f'  CRI step with {lab}: IRI median {np.median(g(kind, "iri")):.4f};  RRI mean {np.mean(g(kind, "rri")):.4f} (sd across windows {np.std(g(kind, "rri")):.4f});'
              f'  grid-posterior sd of IRI {np.median(g(kind, "sd_iri")):.4f};  last-iteration change in IRI: median {100 * np.median(g(kind, "d_last")):.2f}%')
        ar = g(kind, 'absr')
        print(f'      modeled / measured absorption at {AW} (IRI snapped to the nearest grid node): median {np.nanmedian(ar, axis=0)};  scale x{np.exp(np.median(g(kind, "a"))):.2f}, slope {np.median(g(kind, "s")):+.2f}')
    ratio = g('R3', 'iri') / np.maximum(g('S', 'iri'), 1e-9)
    print(f'  IRI (R3 in CRI step) / IRI (S_meas only): median {np.median(ratio):.3f}, p10..p90 {np.percentile(ratio, 10):.3f}..{np.percentile(ratio, 90):.3f}')
    lo = ssa_proxy <= np.percentile(ssa_proxy, 33); hi = ssa_proxy >= np.percentile(ssa_proxy, 67)
    print(f'     weak-absorption third: {np.median(ratio[lo]):.3f} (p10..p90 {np.percentile(ratio[lo], 10):.3f}..{np.percentile(ratio[lo], 90):.3f});  '
          f'strong-absorption third: {np.median(ratio[hi]):.3f} (p10..p90 {np.percentile(ratio[hi], 10):.3f}..{np.percentile(ratio[hi], 90):.3f})')
    print(f'  RRI difference (R3 minus S_meas only): median {np.median(g("R3", "rri") - g("S", "rri")):+.4f}, p10..p90 '
          f'{np.percentile(g("R3", "rri") - g("S", "rri"), 10):+.4f}..{np.percentile(g("R3", "rri") - g("S", "rri"), 90):+.4f}')

if __name__ == '__main__':
    for p in (sys.argv[1:] or DEFAULT):
        run(p)
