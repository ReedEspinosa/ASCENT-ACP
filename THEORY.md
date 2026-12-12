# ASCENT-ACP pipeline: theory basis (as implemented; Sect. 0 = V8, 2026-12-07)

The algorithm as it stands, end to end, with pointers to the deeper
documents: `GRASP_KERNEL_PLAN.md` (forward-engine investigation),
`UNCERTAINTY_MODULE_PLAN.md` (uncertainty design + decisions),
`NETCDF_OUTPUT_SPEC.md` (file layout), `todo_reed.txt` (findings log,
open items), and ISARA_code/`THEORY.md` (the retrieval core).

## 0. V8: per-window optical fit state (2026-12-07; supersedes Sects. 5-6 for the products)

Build spec: `V8_CHANGES_SPEC.md` (evidence in `PSD_FIT_STATE_PLAN.md`);
code: `ASCENT_ACP/fit_state.py`. Sects. 5 and 6 below describe the V6/V7
design and remain correct for the starting CRI and as history.

**What the products are.** Scattering, absorption, extinction and SSA at
every output wavelength, dry, at the humidified reference RH and at
ambient RH, are computed by Mie from ONE state per window: an adjusted
PSD, a CRI (spectrally flat RRI; IRI with k(lambda) = IRI_532
(lambda/532)^-w) and kappa. At the measured channels the modeled dry
values agree with the measurements by construction, to within the
residual two PSD parameters cannot remove (scattering curvature, about
1-2%); that agreement is not a closure test. The adjusted PSD is a fitting
device, not a product; the archived dndlogdp is never modified.

**The state.** The archived window PSD is remapped for the optical-sizer
calibration RI at the CRI (as V7, but the remap is now interpolated
bilinearly between grid candidates, see below), weighted by the impactor
penetration, then multiplied by a concentration scale (all bins) and by
(D_nom/0.2 um)^s on optical-sizer bins above 0.2 um (hinged
counting-efficiency slope). Priors: ln(scale) ~ N(0, 2^2), s ~ N(0, 5^2)
(near-flat regularizers, not statements about the sizer), w ~ N(0, 1).
The diameter shift and the impactor terms are held at their calibration
priors and enter only the uncertainty.

**Algorithm.** Start at the V7 CRI (archived PSD, all PSD nuisances
marginalized linearly, gate min reduced chi^2 <= 1); windows V7 could not
retrieve start at the RRI grid centre with the IRI of the gate-free grid
minimum. Then alternate, both halves under the measurement covariance
S_meas only:
- state step: Gauss-Newton for (ln scale, s, w) at the current CRI;
- CRI step: the ISARA grid search (chi2-wmean, quadrature weights,
  posterior-mean RRI, continuous posterior-median IRI) on the adjusted
  PSD, w fixed, acceptance gate off.
RRI is prior-bound, so the CRI step contracts slowly toward the fixed point
(about 10% of the gap per pass) and small steps are not convergence; the
RRI update is secant-accelerated on the fixed-point residual, and
convergence is judged on the estimated distance to the fixed point
(< 0.001 in RRI, IRI step < 1%, PSD/w steps < 0.005/0.01/0.01), within
`fit_max_iter` = 15 passes (windows V7 could not retrieve start at the grid
centre and need up to ~12). Kappa is then fitted once on the converged
state (ratio objective, gate off). The fixed point is self-consistent but
is a block-coordinate posterior estimate, not the minimum of one cost
(the CRI step takes posterior summaries over the bounded grid).

**Build notes (2026-12-07).**
- Interpolated remap: with the nearest-candidate remap of V7 the
  alternation cycled (period 2-3, RRI +-0.0015) when the CRI sat between
  two grid nodes (SEAC4RS: RRI 1.515, between 1.51 and 1.52); 19% of
  windows failed to converge. `sizing_correction.interpolate` makes the
  state continuous in the CRI.
- Start independence (T2): without the secant, starts from 1.48 to 1.55
  stopped at RRI 1.502-1.524 (amplitude diagnostic 1.00-1.08, products
  within 0.05%); with it, 1.5110-1.5115 and amplitude 1.044 +- 0.001.

**Reporting convention.** Products are reported at the fitted (posterior)
state with posterior uncertainty. The V6/V7 convention ("products are
reported at theta = 0 ... the known-but-uncorrected shift counted as
uncertainty", Sect. 6 item 2) is retired: theta = 0 is the prior mean of
the nuisances, not an estimate of anything, and reporting there was
inconsistent with the retrieval's own posterior.

**Priors decide what the data cannot.** With the sizer RI remap on,
scattering barely responds to RRI, so RRI does not compete with the PSD
modes for the amplitude; the fitted scale carries it and RRI stays at its
uniform-grid prior. Which PSD mode takes the amplitude and the tilt is set
by the choice of fitted and held modes; the products hardly depend on it
(PSD_FIT_STATE_PLAN E1: 0.3-1.8% per prior sigma of the held modes).
Kappa and IRI are effective values conditional on the RI prior and the PSD
state.

**Uncertainty.** The joint Laplace covariance, under the measurement
covariance of the dry channels and the wet enhancement, of the fitted
parameters (ln scale, s, w, IRI, RRI under its uniform-grid variance,
kappa) and the held modes (diameter shift, impactor D50, steepness,
density; N(0,1) in prior-sigma units), evaluated at the reported state
(held modes at 0, not at the joint mode: a small approximation covered by
E1), contracted with every product's finite-difference sensitivities.
The symmetric Laplace conditional variance of IRI (1/H_ii) is replaced by
the grid-posterior variance conditional on RRI, C' = C + (v_grid -
1/H_ii) e e' (one-sided IRI near zero; PSD for any v_grid >= 0). Scattering
and extinction at wavelengths without a scattering measurement also carry
the per-campaign x sizer curvature term: the rms relative error of 550 nm
predicted by a fit without that channel. Sigmas are conditional on the PSD
error model and exclude shape errors outside the fitted modes; they fall
sharply for LAS windows because the amplitude is now pinned by the
nephelometer rather than by the concentration prior, which is real under
the stated priors and optimistic for shape-sensitive products of sizers
with a known size-dependent loss (SEAC4RS LAS).

**Gate and flags.** With 0-2 degrees of freedom left (4 fitted
parameters against 4-6 channels) the V7 reduced-chi^2 gate no longer
means anything. A window fails (retrieval_qc_flag 2) only if the
alternation does not converge or its residual chi^2 under S_meas plus the
curvature term exceeds the 99.9% quantile for its degrees of freedom; in
practice the scattering residual never fails, so quality control rests on
`fit_quality_flag` (large correction against fixed reference sigmas 0.25
on ln amplitude and 0.4 on the slope, prior-limited fits, exact fits,
coarse share > 10%, non-convergence, extreme IRI slope). Flagged windows
are released with their products.

## 1. Data flow

ICARTT files -> merged 1 Hz pickle -> clock alignment -> row QC ->
60 s windows -> ISARA retrieval (table engine, chi2-wmean, covariance
chi^2) -> uncertainty propagation -> grouped netCDF
(`ISARA_{campaign}_{year}_{variant}_{window}s_{version}.nc`).

### 1.1 Measurement basis (V9)

Between loading the merged frame and windowing, every column archived at
STP with per-volume units is converted to ambient temperature and pressure,
x_ambient = x_STP (P/P_ref)(T_ref/T), with the aircraft static P and T
(`basis.py`; plan and as-built notes in `V9_AMBIENT_BASIS_PLAN.md`). Row QC
(next section) is evaluated on the archived values first, so the conversion
does not change which seconds enter a window. Because every retrieval input
of an STP archive is multiplied by the same factor, the retrieved CRI, SSA
and kappa do not depend on the basis; the only way the factor can enter the
fit is through the absolute noise floors of the error models. With
`basis.noise_floor = "scaled"` those floors are multiplied by the
window-mean factor, which makes the chi^2 identical to that of a run on the
archived values (verified on real windows). The alternative reads the
floors as instrument-condition values and applies them unscaled, which
weights absorption less at altitude; the choice is open
(V9_AMBIENT_BASIS_PLAN.md Sect. 8.1).

## 2. Row QC (1 Hz; Kacenelenbogen et al. 2022 A1.1 heritage)

Bitmask per second: cloud (CDP/FCDP number or LWC over threshold,
+/-5 s pad; FCDP values scaled from native #/m^3, kg/m^3 — the V5 fix:
CDP-unit thresholds applied to FCDP had falsely flagged 41-52% of rows),
inlet flag nonzero, dry Sc450 <= 10 Mm^-1 (NaN fails), SSA <= 0.7.
Windows need >= 20 valid seconds; PSD bins need >= 10 valid samples.

## 3. PSD construction and the impactor model

Grid: SMPS (mobility, 0.003-0.094 um) + LAS (dry AmmSO4-optical
diameter, 0.094-3.55 um edges), truncated by a hard cap `psd_max_um`.

**Submicron variant (2021):** the nephelometer samples behind an
impactor with D50 = 1.0 um AERODYNAMIC (Schlosser et al. 2025). A D50
device transmits ~50% at its cut with a gradual rolloff, so any sharp
PSD cut misrepresents the sampled aerosol (both sharp 1.0 and 0.75 um
cuts under-predicted red scattering; V5/V6 finding). Since V6 the
retrieval input is instead WEIGHTED by a log-logistic penetration
P(D_a) = 1/(1+(D_a/D50)^s), s = ln(5.25)/ln(gsd), D_a = dpg*sqrt(rho),
with defaults gsd = 1.15 (assumed; LARGE's measured curve requested) and
rho = 1.77 g cm^-3 (AmmSO4, consistent with the LAS sizing). The
reported windowed PSD stays unweighted; the curve is exported as
`impactor_penetration`. Absorption is bulk (no impactor) in all years —
a documented inconsistency carried by the covariance below.

**Total variant (2020):** no impactor (D50 = 0 disables the weighting
bit-exactly); grid to the LAS top (3.16 um centers) vs a ~5 um inlet.

## 4. Retrieval configuration

Forward engine `table` (in-process Mie over the MOPSMAP single-sphere
efficiency extract; <= 0.21% vs exact Mie; ~100x faster than the
subprocess — both engines and the full ground-truth analysis in
`GRASP_KERNEL_PLAN.md`). Estimator `chi2-wmean` (posterior estimates
over the CRI and kappa grids; `scripts/estimator_study.py`). Dry RRI
grid 1.47-1.56 step 0.01; IRI 0-0.030 (decade points near zero,
2.5/5/7.5e-4, then 0.001 steps); kappa grid `kappa_min` (default -0.10)
to 1.4 step 0.001.

Posterior mechanics (2026-09-03): weights are exp(-n chi^2/2) times the
per-candidate GRID CELL WIDTH (quadrature measure), so grid density is
resolution, not prior — without this, the five quasi-zero IRI points
acted as a density spike that pulled the posterior-mean IRI low and left
absorption under-forecast in clean air (ACTIVATE 2020 low-IRI tercile
closed at 0.56). Point estimates: RRI and kappa = posterior mean; IRI = CONTINUOUS posterior
median (piecewise-linear CDF over the grid cells, interpolated 0.5
crossing — boundary-robust on the one-sided IRI >= 0 axis without
snapping to grid nodes; a discrete quantile had quantized IRI at the
0.001 grid spacing).

The implicit priors this creates: RRI uniform on [rri_min, rri_max]
(mean 1.515, std 0.0287) — and since the per-window likelihood is flat
in RRI (nuisance-parallel; measured posterior std 0.0286), the reported
RRI IS the prior mean with a ~+/-0.002 data tilt. The grid choice is
therefore the RRI prior statement. IRI, by contrast, is well-posed: it
is constrained by the sca/abs RATIO, which is immune to PSD amplitude
error (LAS vs UHSAS IRI agree at r = 0.98 despite a 1.8x amplitude
disagreement between the sizers).

Kappa objective (`isara.kappa_objective`, default `ratio`, 2026-09-03):
the kappa stage fits the forward-modeled scattering ENHANCEMENT
(wet/dry at the retrieved CRI) to the synthesized-wet/measured-dry
target, not the absolute wet coefficient. Under the old absolute fit,
with RRI prior-bound, kappa was the only remaining amplitude degree of
freedom and absorbed the full dry-closure error (SEAC4RS: LAS closure
~0.61 inflated kappa to ~0.30 while UHSAS ~1.06 gave ~0.05 — the entire
sizer split; under `ratio` the two agree to |diff| ~0.001). Negative
kappa (floor `kappa_min = -0.10`): windows whose target enhancement is
< 1 (gamma noise around f ~ 1; thick smoke) retrieve an honest EFFECTIVE
negative kappa instead of hard-failing, and the posterior is not
truncated (biased high) at 0. Negative kappa is statistical, not water
loss: humidified-state products are computed only for kappa >= 0, and
candidates with kappa-Kohler gf^3 < 0.3 at the fit RH are excluded
(complex/divergent growth).

Dry reference of the growth (`isara.kappa_dry_reference`, default
`nephelometer`, V10, 2026-12-12). The dry scattering is the nephelometer
value at its sample RH (adjusted down to `filters.dry_ref_rh` = 40% where
measured above it), and the humidified target is the enhancement from that
RH to 80%. The measured dry state (sizer PSD, dry scattering, retrieved
CRI) is therefore taken at RH_d, the window mean of that RH
(`rh_dry_reference`; the configured constant for campaigns that archive no
nephelometer RH), and the kappa fit, the wet state and the ambient state
count their growth from it:

    gf^3 = (1 + kappa a(RH)) / (1 + kappa a(RH_d)),   a(RH) = RH/(100 - RH).

Kappa is then referenced to 0% RH, as kappa-Kohler defines it. Through V9
(`zero`) the measured dry state was treated as free of water, gf^3 = 1 +
kappa a(RH). The fit reproduces the same wet/dry size ratio either way, so
the V9 kappa is smaller by a known factor, kappa/kappa_V9 = a_w / (a_w -
(1 + kappa_V9 a_w) a_d): 7 to 28% in the campaign medians. The wet (80%)
products do not change. The ambient products do: an ambient state at the
nephelometer RH is now the measured dry state itself (growth factor 1,
where V9 grew it), and below that RH the growth factor is below 1. The
"dry" products stay what they were, the state as measured. The uncertainty
of RH_d is not propagated. ISARA_code `THEORY.md` Sect. 4 has the
derivation; a sizer that samples drier than the nephelometer is not
modeled.

## 5. The chi^2: instrument sigmas + marginalized model uncertainty (V7-V9)

Per-window 1-sigma instrument models (port of
`ACMAP_Meloe/ISARA/aerosol_insitu_uncertainty_models.md`, "UM";
`ASCENT_ACP/uncertainty_models.py`): nephelometer three-term model
(f_rel by regime, white noise @30 s reference, zero-cycle floor), PSAP
model including the (0.016 * b_sp)^2 scattering-subtraction term with the
MEASURED scattering, LAS per-bin Poisson + relative terms. Rule: sigma
models always evaluate on measured window means, never retrieved values.

The CRI-stage misfit is the generalized chi^2 = r' S^-1 r / 6 with

    S = Sigma_meas + sum_k dy_k dy_k'

- Sigma_meas: white/floor diagonals plus the marginal relative terms
  split half-independent (diagonal) / half-common (rank-1) — the UM
  f_rel values are marginals with unquantified cross-channel
  correlation; the even split preserves each channel's marginal sigma.
- dy_k: secant coefficient signatures of the correlated MODEL nuisances,
  evaluated per window at a reference CRI: PSD diameter scale
  (lnD +/- `sizing_residual_lnd`, fully correlated — the dominant term),
  PSD concentration scale (+/- `n_scale_sigma`: sizer-specific since
  2026-09-03 — 0.20 in the LAS campaign configs after the SEAC4RS LAS
  dry-closure ~0.6 finding, 0.10 for UHSAS/default), and (submicron)
  impactor D50 +/-10%, gsd, rho +/- 0.2.

This makes the gate (min reduced chi^2 <= 1) and the posterior weights
MARGINAL over known model uncertainty: residuals along a known nuisance
direction are forgiven; spectrally inconsistent residuals of the same
size still fail. Consequences observed: 2021 successes 1442 -> 2173 vs
the conditional (diagonal) gate, and the 2021 median RRI relaxed from
1.552 (railed against the grid ceiling, compensating the sizing deficit)
to 1.516.

The kappa-stage sigma is ratio-based (the target is synthesized from the
same dry channel, so calibration cancels): 1% gamma-parameterization
term + the non-cancelling noise floor. Since the `ratio` kappa objective
(sec. 4) the RESIDUAL is ratio-based too, so the sigma budget and the
fit are finally the same framing — previously the sigma assumed
cancellation the absolute fit did not deliver.

Interpretation (2026-09-03): this marginalized chi^2 is the PROFILE
LIKELIHOOD of a joint retrieval over (CRI, N-scale, lnD shift, impactor
parameters) with Gaussian priors — the PSD amplitude is retrieved
implicitly; we simply report the measured-PSD forward state and carry
the nuisance MAP separately (sec. 6). A large calc-vs-measured
scattering gap is therefore not an unexplained residual: it is the
retrieved sizer amplitude error displayed in scattering space
(`scattering_dry_closure_ratio`). The SSA closure offsets in the v4
files are exactly the sca-vs-abs closure DIFFERENTIAL (common-mode
amplitude cancels in SSA); letting CRI or kappa absorb that amplitude
error is the leak class this design exists to prevent.

## 6. Uncertainty propagation (V9; `ASCENT_ACP/uncertainty_propagation.py`)

Per retrieved window, with NO retrieval reruns (all linear algebra on
quantities the grid search already produces, plus ~milliseconds of
forward evaluations):

1. **Posterior (noise) term:** the chi2-wmean posterior covariance of
   (RRI, IRI) — computed with the same S as the retrieval — mapped
   through finite-difference Jacobians of every product (sca/abs/ext/SSA
   per state and wavelength, AE, humidified CRI, gf) w.r.t. (RRI, IRI),
   plus the kappa-posterior term through d/d kappa.
2. **Nuisance term, joint-posterior accounting:** the nuisance
   amplitudes theta (1-sigma units, coefficient signatures D from S) are
   CONDITIONED on the fit residual at the reported CRI:

       theta_hat = D (S + Cov_yy)^-1 r,   Sigma_theta = I - D (S + Cov_yy)^-1 D'

   Product sigmas use the posterior second moment
   E[theta theta'] = Sigma_theta + theta_hat theta_hat' contracted with
   each nuisance's DIRECT product sensitivity (signed secant at fixed
   CRI). Products are reported at theta = 0, so the known-but-uncorrected
   shift theta_hat contributes to the uncertainty rather than being
   corrected (per project decision — no fudge factors). [RETIRED in V8,
   Sect. 0: products are now reported at the fitted state; theta = 0 is
   only the prior mean of the nuisances.] Directions the
   measurements observe collapse toward measurement precision (e.g.
   calculated scattering at measured wavelengths); unobserved directions
   stay at prior width (e.g. most of the AE tilt).
3. **Diagnostics:** `sizing_scale_shift` = the posterior-mean lnD shift
   per window (2021: median +0.045, IQR +0.03..+0.06 — a systematic
   LAS-calibration offset in the submicron configuration; 2020: median
   +0.006, centered on zero); `uncertainty_flag` bitmask marking windows
   where the linearization is stressed (RRI/IRI near a grid edge,
   min chi^2 near the gate, large ambient growth).
4. **MAP-fit PSD outputs (2026-09-03):** the same theta_hat is exported
   as point diagnostics under `/windowed/retrievals`:
   `psd_scale_factor_fit` (1 + theta*sigma_N) and
   `scattering/absorption_dry_fit` = y0 + D' theta_hat, the first-order
   forward state at the retrieved CRI and the MAP-adjusted PSD. This
   makes the implicit joint retrieval explicit: the residual of
   `*_dry_fit` vs measured should sit at instrument level when the
   nuisance model is adequate (SEAC4RS LAS 2-flight: raw closure 0.60 ->
   fit 0.98, decomposed as scale 1.14 x lnD +0.11). The archived
   dndlogdp is never modified.
5. **Nonlinear fit state (V7, 2026-12-03):** the linear step above is
   only the first Gauss-Newton iteration. y0 + D' theta_hat is not the
   forward model of the PSD that theta_hat describes (scattering is
   convex in lnD and the scale and shift terms multiply): on SEAC4RS the
   adjusted PSD scattered ~2% (UHSAS) to ~8% (LAS) more than the linear
   prediction. V7 minimizes
   (y_meas - y(theta))' (S_meas + Cov_yy)^-1 (y_meas - y(theta)) + theta'theta
   with the full forward model (central-difference Jacobians, step
   halving; `uncertainty_propagation._iterated_map`) and reports
   `*_dry_fit` as Mie on that one PSD state at every output wavelength
   (`/channel_measured` marks which channels constrain it). Sigma_theta
   in item 2 becomes the Laplace covariance (I + J N^-1 J')^-1 at the
   solution. SEAC4RS check (300 windows): scattering closure unchanged
   (fit/meas 0.93-1.04), LAS lnD shift 0.109 -> 0.090, nuisance sigma of
   calculated 550 nm scattering -17% (LAS) / +4% (UHSAS). The CRI-stage
   marginalization (S = S_meas + D'D, D at reference CRI 1.52/0.005) is
   still linear in theta; D varies < 2.5% across the RRI grid.

Documented v1 simplifications: kappa sigma is the grid-posterior std
only (PSD nuisances cancel in the wet/dry ratio — an assumption under
the old absolute kappa fit, a construction under the `ratio` objective);
nuisances
independent; theta conditioning uses the posterior (not prior) CRI
spread; PSD gap-filling unmodeled. One-off OAT re-retrieval validation
of the linearization is on the todo list (not release-gating).

Output: `/windowed_uncertainty/{observations,retrievals}` netCDF groups
mirroring `/windowed` names and dims (1-sigma values; see
`NETCDF_OUTPUT_SPEC.md`).

## 7. Key empirical findings (full log in todo_reed.txt)

- FCDP units bug (V5): cloud filter applied CDP-unit thresholds to
  FCDP's #/m^3 / kg/m^3 data; fix multiplied valid windows ~6x.
- Forward-engine ground truth: MOPSMAP dataset point-values and
  (de-smoothed) GRASP kernels are both ~exact for broad PSDs; the table
  engine ships; GRASP kernels retained for shape studies via
  GEOSmie_TOA `kerneloptics.py` (`GRASP_KERNEL_PLAN.md`).
- Estimator study: chi2-weighted mean beats mean-of-accepted (fragile
  binary gate), plain mean of chi^2<1 (grid-shape dependent) and
  min-chi^2 (noisiest).
- 2021 spectral misfit: both sharp submicron cuts under-predict red
  scattering; no impactor steepness fixes it; a uniform +~4% diameter
  scale closes it — a correlated LAS sizing offset (RI different from
  the AmmSO4 calibration), degenerate with RRI. Now marginalized in the
  chi^2, quantified per window by `sizing_scale_shift`, and the target
  of the HIGH-PRIORITY raw-signal LAS refit.
- 2020 failed windows: dominated (91% of chi^2) by absorption spectra
  with substantial blue absorption but Abs660 <= 0 (54% of failures) —
  unphysical, likely a PSAP correction artifact; reconsideration queued.
- sigma(AE) is dominated by the sizing nuisance (~90%), rising with
  AE-vs-size sensitivity; after V9 conditioning it is flat-to-decreasing
  with ambient extinction.
- Kappa amplitude leak (2026-09-03, SEAC4RS): with RRI prior-bound,
  the ABSOLUTE kappa fit made kappa the only amplitude knob — the
  LAS/UHSAS kappa split (0.30 vs 0.05, DASH-SP ~0.18 between) was
  entirely the dry-closure ratio (0.61 vs 1.06) leaking into kappa
  (kappa vs ln-closure r ~ -0.4 within each run). The `ratio` objective
  collapses the split to |diff| ~0.001, r = 1.000. Remaining
  ISARA-vs-DASH offset = LARGE-gamma-vs-DASH-GF disagreement + size
  selection, not retrieval error.
- IRI zero-boundary bias (2026-09-03): absorption closure was
  IRI-tercile-dependent (ACTIVATE 2020: 0.56 low tercile vs 0.87 high)
  — the quasi-zero IRI grid cluster + one-sided posterior mean pulled
  IRI low in clean air. Fixed by quadrature weights + posterior-median
  IRI; SEAC4RS LAS low tercile 0.51 -> 0.64, stratification gone.
- RRI prior dominance measured: per-window posterior std 0.0286 vs
  uniform-grid prior std 0.0287 (<1% narrowing); LAS and UHSAS retrieve
  identical RRI despite opposite amplitude errors. The reported RRI is
  the grid-center prior with a ~+/-0.002 tilt; choose [rri_min,rri_max]
  accordingly.
- LAS-vs-UHSAS amplitude: in the 110-700 nm overlap band LAS carries
  ~69% of UHSAS's surface (median; number ~84%) in SEAC4RS — the basis
  for the sizer-specific `n_scale_sigma` (LAS 0.20 vs UHSAS 0.10).
