# V8 changes spec

Written 2026-12-07 (Reed + Claude). Status: **DRAFT FOR FINAL REVIEW, not
implemented.** Baseline: V7 (commit acee2f8, files of 2026-12-03).

This is the single build spec for V8. It merges:

- `PSD_FIT_STATE_PLAN.md` (2026-12-07, approved approach): per-window PSD
  fit state, "fit, then model everything". Its requirements R1-R9 and
  tests T0-T6 are carried here with the same labels; its evidence tables
  (Sect. 2 and 7) and `scripts/fit_state_checks.py` stay there as the
  record.
- Decisions from the 2026-12-04..07 discussion of the V7 outputs:
  remove the `*_calculated` variables, one forward state for all
  products, posterior-state reporting convention, spectral IRI.
- `NUISANCE_POOLING_PLAN.md` is tabled (out of scope, Sect. 10).

Section 11 collects every choice still open for the final review. Items
marked **[proposed]** are my recommendations that were not explicitly
decided in discussion.

## 1. Summary

1. Each window gets one optical state (PSD correction, CRI with a
   spectral IRI, kappa). Every dry, humidified and ambient product is
   computed from that state and labelled "modeled".
2. The PSD correction is fitted on two modes with weak priors: a
   concentration scale and a size-dependent counting-efficiency slope on
   the optical-sizer bins. All other PSD error modes stay at their prior
   and are carried as uncertainty.
3. The CRI, the IRI spectral slope, the PSD correction and kappa are made
   mutually consistent by alternating to convergence. This replaces the
   V7 order: CRI first, fit state afterwards.
4. Products are reported at the fitted state with posterior uncertainty.
   The V6/V7 convention (report at the archived PSD, count the known
   shift as uncertainty) is retired.
5. `*_calculated` variables and the PSD-state diagnostics that no longer
   apply are removed. The fitted correction itself is exported with
   z-scores and flags.
6. Bug fix: the uncertainty and fit stage fails on every window of
   campaigns without a 450 nm channel (KORUS-AQ, Sect. 8).

## 2. Output philosophy (goes into THEORY.md and the file comments)

- **What the products are.** Scattering, absorption, extinction and SSA
  at every output wavelength, dry, at the humidified reference RH and at
  ambient RH, computed by Mie from one state per window. At measured
  channels the modeled values agree with the measurements by
  construction; that agreement is not a closure test (R9).
- **What the PSD correction is.** A fitting device. It moves the archived
  PSD along its two best-conditioned error modes until Mie reproduces the
  measured optics. The adjusted PSD is not a product and is not claimed
  to be correct (PSD_FIT_STATE_PLAN E1: once the anchors are reproduced,
  products change by only 0.3-1.8% per prior sigma of the unfitted
  modes). The archived `dndlogdp` is never modified.
- **Priors decide what the data cannot.** RRI and the PSD modes compete
  for the same amplitude direction. The measurements fix their combined
  effect, and the priors (the bounded RRI grid is itself a uniform RRI
  prior, plus the PSD-mode priors) decide the split. RRI stays
  prior-bound; with the sizer RI remap on, scattering barely responds to
  it (E2). Kappa and IRI are therefore effective values, conditional on
  the RI prior and the PSD state.
- **Reporting convention.** Products are reported at the fitted
  (posterior) state with posterior uncertainty. The old theta = 0 is the
  prior mean of the nuisances, not an estimate of anything, so reporting
  there was inconsistent with the retrieval's own posterior. At
  convergence the state is the fixed point of the alternation in
  Sect. 3.4 (a block-coordinate posterior estimate, not a strict joint
  MAP); the docs should say so.
- **Uncertainty is conditional on the error model.** Sigmas include the
  measurement covariance, the unfitted PSD modes at prior width and the
  RRI prior. They do not include PSD shape errors outside the fitted
  modes. Sigmas therefore fall sharply for LAS windows, because the
  amplitude is now pinned by the nephelometer rather than by the 20%
  concentration prior. That fall is real under the stated priors, and
  shape-sensitive products (wavelengths away from measured channels,
  growth beyond the bin grid) can be optimistic, especially for sizers
  with a known size-dependent loss (SEAC4RS LAS). Say this in the
  comments.

## 3. Retrieval and fit state

### 3.1 Parameters per window

| parameter | role | prior | constrained by |
|---|---|---|---|
| ln(scale) | concentration scale, all PSD bins | N(0, 0.5^2) start (R1, set in T3) | scattering amplitude |
| s | counting-efficiency slope, optical-sizer bins: dN/dlogDp x (D/D0)^s | N(0, 1.0^2) start (R1, set in T3) | scattering spectral tilt |
| RRI | real RI, spectrally flat | uniform on the grid (1.47-1.56) | prior-bound (E2) |
| IRI_ref | imaginary RI at lambda_ref = 532 nm | grid (as V7) | absorption amplitude / SSA |
| w | IRI spectral slope: k(lambda) = IRI_ref (lambda/532)^(-w) | N(0, 1.0^2) **[proposed sigma]** | absorption spectral shape |
| kappa | hygroscopicity on the same state (R5) | grid (as V7, floor -0.10) | wet/dry enhancement |

Not fitted, held at their calibration priors and carried as uncertainty
(R3): diameter shift (sigma_lnD 0.05 primary / 0.10 fallback with the RI
remap on), impactor D50 (10%), steepness (gsd x1.09), density
(0.2 g cm-3). Do not add fitted modes without a channel to constrain
them.

### 3.2 PSD state, order of operations

archived window PSD -> optical-sizer RI remap at the candidate CRI (as
V7) -> impactor penetration weighting -> x scale (all bins) -> x
(D_nom/D0)^s (optical-sizer bins only, nominal bin diameters so the mode
does not change with the CRI).

- Pivot D0: chosen to minimise the scale-slope correlation (R2); 0.2 um
  in the checks, a value nearer the scattering-weighted diameter is
  expected to decorrelate better. Set once per sizer type in code,
  documented, not per campaign **[proposed]**.
- T5b may require hinging the slope above the SMPS overlap (Sect. 11).

### 3.3 Spectral IRI

k(lambda) = IRI_ref (lambda/532)^(-w). Flat IRI is w = 0. Note that flat
IRI already gives an absorption Angstrom exponent near 1.4 for these
fine-mode PSDs, not 1.

V7 evidence (absorption Angstrom exponent, AAE): campaign
absorption-weighted measured / flat-IRI modeled = 2.40 / 1.36 on SEAC4RS
(smoke, brown-carbon-like), 0.94 / 1.41 on DISCOVER-AQ 2013TX
(BC-like), 1.43 / 1.39 on ACTIVATE 2022. The per-window measured-AAE
1-sigma is about 5.6 (two channels, SEAC4RS), 1.8 (ACTIVATE 2022) and
1.1 (2013TX). So w is prior-bound in weak-absorption windows and
data-driven in plumes, where the brown-carbon signal is.

- The optical-sizer RI remap uses IRI_ref (sizer wavelengths 633/1054 nm
  are outside the fitted range; the remap is weakly IRI-sensitive)
  **[proposed]**.
- Humidified states mix k(lambda) with water per wavelength.
- RRI dispersion is not added (Sect. 10).

### 3.4 Algorithm (R4, R5)

Start: the V7 CRI (archived PSD, linear marginalization of all
nuisances). Then iterate:

1. **State step.** At the current (RRI, IRI_ref, kappa), Gauss-Newton for
   (ln scale, s, w) against the dry scattering and absorption channels,
   under S_meas plus the R3 modes at prior width, with the R1 priors
   (extends `_iterated_map`).
2. **CRI step.** On the adjusted PSD, the ISARA grid search for (RRI,
   IRI_ref) with w fixed, the chi^2 covariance marginalizing ONLY the R3
   modes (D rows at the adjusted PSD).
3. **Kappa step.** Kappa fitted on the same state (ratio objective
   unchanged), so the modeled enhancement at the wet wavelength
   reproduces the synthesized target.
4. Stop when |delta ln scale| < 0.005, |delta s| < 0.01, |delta w| < 0.01
   and the CRI estimate is unchanged on the grid, or after N_max = 6
   iterations. Non-convergence sets a flag bit (Sect. 5) **[proposed
   thresholds]**.

At convergence the modeled dry scattering and absorption reproduce the
measured channels within what the degrees of freedom allow (Sect. 3.5);
T2 checks that the result does not depend on the starting CRI.

Forward-model requirement: the CRI step and every product call need
IRI per wavelength. Extend ISARA `sphere_optics.Model` and the `Retr_CRI`
candidate loop to accept k(lambda) (ISARA_code change, own branch). Table
engine only; raise if `forward_engine` is "mopsmap" with pooled LUTs.

### 3.5 Degrees of freedom and the acceptance gate

Fitted per window: ln scale, s, IRI_ref, w (4), plus kappa from the wet
channel. RRI is prior-bound.

| campaign | scattering | absorption | data | fitted | left |
|---|---|---|---|---|---|
| ACTIVATE, DISCOVER-AQ | 450/550/700 | 470/532/660 | 6 | 4 | 2 |
| SEAC4RS | 450/550/700 | 470/532 | 5 | 4 | 1 |
| KORUS-AQ | 550/700 | 532/660 | 4 | 4 | 0 |

The V7 reduced-chi^2 gate (min chi^2 <= 1 over the grid) no longer means
what it did with 0-2 degrees left. New gate **[proposed form; thresholds
after T3/T4]**:

- `retrieval_qc_flag = 2` (attempted, failed) when the alternation does
  not converge, or the residual chi^2 at convergence (scattering
  curvature, plus the third absorption channel where there is one, under
  S_meas plus the T4 curvature term) exceeds its 99.9% quantile for the
  window's degrees of freedom.
- Parameter plausibility (R8 z-scores) only flags; it does not fail the
  window. Whether flagged windows are released is open (Sect. 11).
- KORUS-AQ fits exactly and has no internal check; say so in its notes
  and set the exact-fit bit.

## 4. Uncertainty (R7)

Sigma of every modeled product, and of IRI_ref, w and kappa:

- Laplace covariance of the fitted parameters (ln scale, s, w, plus the
  CRI posterior and kappa) under the measurement covariance;
- plus the R3 modes at prior width through their direct product
  sensitivities;
- plus the RRI prior (uniform grid) through the product Jacobians;
- plus, at unmeasured wavelengths only, the per-campaign curvature
  residual from T4.

The V7 term that counted the known-but-uncorrected shift as uncertainty
(theta theta') goes away, because the correction is now applied.

Checks: at a measured wavelength the modeled sigma comes out close to the
measurement sigma (calibration does not average down). The kappa sigma is
no longer the grid-posterior std alone: it includes the PSD state and the
RRI prior (E2: kappa moves +5 to +8% per +0.03 RRI).

## 5. Output changes

Names follow the existing `<quantity>_<state>_<suffix>` pattern;
`/windowed_uncertainty` mirrors every rename. Version tag V8.

### 5.1 Removed

| variable(s) | reason |
|---|---|
| `{scattering,absorption,extinction,ssa}_dry_calculated` (+ sigmas) | replaced by `*_dry_modeled` (decided) |
| `scattering_dry_closure_ratio` | equivalent to 1 / `psd_correction_amplitude` at 550 nm; the R8 outputs record the correction **[proposed]** |
| `/windowed_uncertainty/retrievals/sizing_scale_shift` | the diameter shift is no longer fitted (R3) |
| `psd_scale_factor_fit` | replaced by `psd_correction_scale` |
| `effective_radius_fit` | the adjusted PSD is not a product **[proposed]** |
| `dndlogdp_wet`, `dndlogdp_ambient`, `surface_beyond_grid_{wet,ambient}` | archived PSD grown by fit-state kappa would mix states (R6); the PSD is not a product **[proposed]** |
| `cri_min_chi2`, `cri_n_accepted`, `refractive_index_{real,imag}_accepted_std` | V7 grid-gate diagnostics; replaced by `fit_residual_chi2`, `fit_dof`, `fit_quality_flag` and the full-budget sigmas **[proposed]** |
| `kappa_min_chi2`, `kappa_std` | one wet channel, one parameter (exact); sigma lives in `/windowed_uncertainty` **[proposed]** |

### 5.2 Renamed (and redefined as fit-state products)

| V7 | V8 |
|---|---|
| `scattering_dry_fit`, `absorption_dry_fit` | `scattering_dry_modeled`, `absorption_dry_modeled` |
| `{scattering,absorption,extinction,ssa}_{wet,ambient}_calculated` | `..._{wet,ambient}_modeled` |
| `/windowed_uncertainty/.../angstrom_exponent_{dry,ambient}_calculated` | `..._modeled` (wavelength pair from config, Sect. 8) |

### 5.3 Added

| variable | content |
|---|---|
| `extinction_dry_modeled`, `ssa_dry_modeled` | same four quantities in every state, for uniformity **[proposed; earlier I suggested no dry extinction]** |
| `refractive_index_imag_spectral_slope` (+ sigma) | w; `refractive_index_imag` (and `_wet`, `_ambient`) become "at 532 nm", stated in attributes |
| `psd_correction_scale` (+ sigma) | fitted scale |
| `psd_correction_slope` (+ sigma) | fitted s, with D0 in attributes |
| `psd_correction_amplitude` | pivot-independent: modeled dry Sc550 of the fit state / of the archived PSD at the same CRI (R8) |
| `psd_correction_amplitude_z`, `psd_correction_slope_z` | z-scores against the fixed reference sigmas 0.25 on ln(amplitude) and 0.4 on the slope, the same for every campaign and sizer (decided) |
| `fit_residual_chi2`, `fit_dof` | residual at convergence and its degrees of freedom (Sect. 3.5) |
| `fit_quality_flag` | bitmask, Sect. 5.4 |
| `coarse_scattering_fraction` | APS-based (LAS above 1 um on ACTIVATE) supermicron share of scattering; fill where no coarse sizer (T6) |

### 5.4 `fit_quality_flag` bits

1 large correction, amplitude (|z| > 3); 2 large correction, slope
(|z| > 3); 4 prior-limited (posterior sd / prior sd > 0.7 for scale, s
or w **[proposed threshold]**); 8 exact fit (no degrees of freedom); 16
coarse share above ~10% (T6); 32 alternation did not converge.

Expected rates from the smoke test: slope bit on 49% of SEAC4RS UHSAS
windows (per-flight median 2.0-4.8 sigma, highest on the last two UHSAS
flights), 6% on DISCOVER-AQ 2014, at most 2% elsewhere; amplitude bit at
most 2% anywhere. The flag marks disagreement between the sizer and the
nephelometer spectrum; it cannot say which is wrong.

### 5.5 Unchanged from V7

`/channel_measured`, `psd_optical_sizer` and the config sizer caveats,
all `/observations` and `/windowed/observations` content, `kappa`,
`refractive_index_real`, growth factors and humidified CRIs (values
change through the new state, meaning does not), `retrieval_qc_flag`
(new gate, same flag values), `uncertainty_flag` (bits reviewed in
implementation).

### 5.6 Config

- New (`IsaraConfig`): `fit_scale_prior_ln` (0.5), `fit_slope_prior`
  (1.0), `iri_slope_prior` (1.0), `iri_ref_nm` (532), `fit_max_iter`
  (6).
- The R8 reference sigmas (0.25, 0.4) and the 3-sigma threshold are
  module constants, not config, so no campaign can tune them.
- Removed: `n_scale_sigma`, `fallback_n_scale_sigma` (the scale is now
  fitted). `sizing_residual_lnd` and `fallback_sizing_residual_lnd`
  remain (R3 uncertainty).
- All configs bumped to V8.

## 6. Documentation (R9)

- `THEORY.md`: new section on the fit state (Sect. 2 and 3 here), the
  reporting convention, the gate, and the conditional nature of the
  sigmas; retire the "products reported at theta = 0" paragraph with a
  note on why.
- Variable comments: modeled values at measured channels agree by
  construction; the adjusted PSD is a fitting device; kappa and IRI are
  effective values; uncertainty conditional on the PSD error model,
  shape errors excluded.
- `NETCDF_OUTPUT_SPEC.md` v8 addendum with the Sect. 5 tables.
- Campaign notes: per-campaign T3 and T4 results; KORUS-AQ exact-fit
  caveat; CRDS extinction stays an instrument cross-check, not
  validation.
- `todo_reed.txt`: the counting-efficiency nuisance item becomes
  implemented (it is R2); the pooling entry points to its tabled plan.

## 7. Tests

Unit and synthetic, before release of any campaign:

- **T0 Identity.** Slope and w disabled, scale prior at its V7 width,
  one iteration: reproduces the V7 fit state to numerical precision.
- **T1 Synthetic recovery.** Windows simulated from real PSDs with known
  scale, slope and w, draws of the R3 modes and measurement noise. Judge
  the products: f(RH) at 90 and 95%, scattering and absorption at
  unmeasured wavelengths. 1-sigma coverage near 68%.
- **T2 Consistency.** Converged state reproduces measured scattering,
  absorption and wet enhancement; no dependence on the starting CRI.

On every campaign config (T3, T4, T5b), and where applicable (T5, T6):

- **T3 Cross-campaign parameters.** Per flight x sizer: scale, slope and
  w distributions, flag rates, residual, and the shift of IRI, SSA and
  kappa against V7 with the cause of each stated. Sets the R1 prior
  widths.
- **T4 Spectral curvature (diagnostic).** Hold out 550 nm, predict it
  from 450 and 700 nm with Mie on the adjusted PSD and with an Angstrom
  power law. Smoke test: Mie about 2x better on SEAC4RS and 2013CA, about
  2x worse on ACTIVATE 2021/2022 and 2013TX (550 nm predicted 5-6% high).
  Report per campaign, carry the curvature residual in the sigma of
  interpolated wavelengths, and find the cause where Mie loses.
- **T5 Two sizers, one aerosol.** SEAC4RS, DISCOVER-AQ 2013CA and 2014:
  modeled products from the UHSAS and LAS states must agree; the two
  adjusted PSDs must be closer than the archived ones, weighted by each
  bin's share of Sc550. Also the planned LAS-vs-UHSAS IRI check from the
  V7 todo (the 14% absorption-consistency gap on SEAC4RS LAS windows,
  z = +0.32, which R4 is expected to remove).
- **T5b Independent sizers at the ends.** Adjusted vs archived PSD
  against the APS above 0.56 um and the SMPS overlap (0.1-0.25 um); if
  the slope contradicts the SMPS overlap, hinge it at D0 and repeat.
- **T6 Coarse share.** APS-based supermicron share per window (2013TX
  total variant; submicron variants for absorption).

Not validation (do not report as such): modeled vs measured agreement at
fitted channels; CRDS extinction vs modeled extinction.

Regression harness: `compare_nc_versions.py diff` V7 -> V8 with a map
listing every rename, drop and addition in Sect. 5; `/observations` and
`/windowed/observations` must match exactly.

## 8. Bug fixes

- **KORUS-AQ uncertainty and fit stage.** `uncertainty_propagation._products`
  hard-codes the Angstrom exponent as 450/700 nm
  (`uncertainty_propagation.py:177`). KORUS-AQ has no 450 nm channel, so
  every one of its 554 retrieved windows raises (`uncertainty_error`
  "450") and V6/V7 KORUS-AQ files carry no fit outputs and no product
  sigmas. Derive the pair from the config (lowest and highest dry
  scattering wavelengths) and record it in the variable attributes.
- Audit for other hard-coded wavelengths (export long names "450-700",
  plotting) in the same pass.

## 9. Code touchpoints

- `ISARA_code`: per-wavelength IRI in `sphere_optics.Model`,
  `Retr_CRI`, `Retr_kappa` and `humidified_optics` (own branch, merged
  before the ASCENT changes).
- `uncertainty_propagation.py`: state step (scale, s, w), CRI-step
  covariance with R3 rows only, R7 budget, curvature term, KORUS fix.
  Becomes the home of the alternation, or move it to a new
  `fit_state.py` **[proposed]**.
- `isara_bridge.py`: adjusted PSD and w into the CRI step; per-window
  state passed between steps.
- `run.py`: the alternation inside the retrieve stage; state
  checkpointed with the bundle.
- `netcdf_export.py`: Sect. 5; coarse share from the APS.
- `config.py` and all configs: Sect. 5.6.
- Tests for T0-T2 and the KORUS case; update `test_fit_state.py`.

## 10. Out of scope (V8)

- Flight-level pooling (`NUISANCE_POOLING_PLAN.md`, tabled 2026-12-07:
  it cannot make within-flight RRI retrievable in a sizing-corrected run,
  and what it would do instead is closer to massaging than a product).
- Retrieving RRI (needs another observable; ISARA issue #19).
- RRI spectral dispersion: its signature is nearly the same as PSD-shape
  errors and per-channel nephelometer calibration; at most a later
  uncertainty-only term.
- Output wavelengths outside 450-700 nm and angular quantities.
- ASIA-AQ 2024 and DISCOVER-AQ 2011 (no V6/V7, untested).

## 11. Open choices for the final review

From `PSD_FIT_STATE_PLAN.md`:

1. Prior widths for scale and slope (R1), after T3.
2. Whether windows with the large-correction bits are released.
3. If T5b contradicts the SMPS overlap: hinge the slope above it, or
   accept the power law as a fitting device.

From this merge **[proposed above]**:

4. Prior sigma for the IRI spectral slope w (1.0 proposed).
5. Drop `scattering_dry_closure_ratio` (relation to
   `psd_correction_amplitude` documented), or keep it.
6. Uniform four quantities (scattering, absorption, extinction, SSA) in
   every state, including dry extinction and SSA.
7. Drop `effective_radius_fit` and the humidified PSDs
   (`dndlogdp_wet/_ambient`, `surface_beyond_grid_*`), or recompute them
   on the fit state with a "fitting device" caveat.
8. Drop the V7 grid-gate diagnostics (`cri_min_chi2`, `cri_n_accepted`,
   `*_accepted_std`, `kappa_min_chi2`, `kappa_std`).
9. Gate form and thresholds (Sect. 3.5), convergence thresholds
   (Sect. 3.4), prior-limited threshold (Sect. 5.4).
10. Pivot D0 fixed per sizer type in code vs per config.
11. RI remap with IRI_ref vs k(lambda_sizer).

## 12. Build order and effort

1. ISARA per-wavelength IRI + identity tests (~0.5 day).
2. State step, CRI step, kappa on state, alternation; T0-T2 (~2.5 days).
3. R7 uncertainty, curvature term, KORUS fix (~1 day).
4. Export changes, flags, coarse share, config, docs (~1.5 days).
5. Runs on all nine configs; T3-T6 and write-up per campaign
   (~2-3 days). Release gate: T0-T2 pass, T3/T4 reviewed per campaign.

Total ~8 days.
