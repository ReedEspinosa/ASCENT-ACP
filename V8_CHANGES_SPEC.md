# V8 changes spec

Written 2026-12-07 (Reed + Claude). Status: **IMPLEMENTED 2026-12-07**
(ASCENT-ACP 89a307a and later, ISARA_code dd1b9b8); as-built deviations in
Sect. 13. Baseline: V7 (commit acee2f8, files of 2026-12-03).

Reviewed 2026-12-07 in a second session, with a numerical emulation of
the state step on five campaigns (`scripts/v8_state_step_checks.py`,
scattering channels only). Corrections are marked **[review]**. The three
that change results: Sect. 3.1 (near-flat priors), Sect. 3.4 (fit
covariance without the unfitted modes; kappa after the loop) and Sect. 4
(joint uncertainty). Q1, added the same day: the CRI step also uses
S_meas only (Sect. 3.4, with its consequences in Sect. 4). No choice is
left open: Sect. 11.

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

Section 11 lists every decision. Items marked **[proposed]** were
recommendations not explicitly decided in discussion; as of 2026-12-07
every one of them is ADOPTED AS WRITTEN unless Sect. 11 says otherwise.

## 1. Summary

1. Each window gets one optical state (PSD correction, CRI with a
   spectral IRI, kappa). Every dry, humidified and ambient product is
   computed from that state and labelled "modeled".
2. The PSD correction is fitted on two modes with near-flat priors: a
   concentration scale and a size-dependent counting-efficiency slope on
   the optical-sizer bins above 0.2 um. All other PSD error modes stay at their prior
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
  construction, to within the residual two parameters cannot remove
  (spectral curvature: about 1% or less per scattering channel on
  SEAC4RS and ACTIVATE 2020, 2-4% on ACTIVATE 2022 and DISCOVER-AQ 2013TX
  **[review]**); that agreement is not a closure test (R9).
- **What the PSD correction is.** A fitting device. It moves the archived
  PSD along its two best-conditioned error modes until Mie reproduces the
  measured optics. The adjusted PSD is not a product and is not claimed
  to be correct (PSD_FIT_STATE_PLAN E1: once the anchors are reproduced,
  products change by only 0.3-1.8% per prior sigma of the unfitted
  modes). The archived `dndlogdp` is never modified.
- **Priors decide what the data cannot.** With the sizer RI remap on,
  scattering barely responds to RRI (E2), so RRI does not compete with
  the PSD modes for the amplitude: the amplitude is carried by the
  fitted PSD scale, and RRI stays at its prior (the bounded grid is a
  uniform RRI prior). Which PSD mode takes the amplitude and the tilt is
  set by which modes are fitted (scale, slope) and which are held at
  their priors (R3); E1 shows the products hardly depend on that choice.
  Kappa and IRI are effective values, conditional on the RI prior and
  the PSD state. **[review: the earlier wording, RRI and PSD modes
  competing for the same amplitude direction, described the forward
  model without the remap.]**
- **Reporting convention.** Products are reported at the fitted
  (posterior) state with posterior uncertainty. The old theta = 0 is the
  prior mean of the nuisances, not an estimate of anything, so reporting
  there was inconsistent with the retrieval's own posterior. At
  convergence the state is the fixed point of the alternation in
  Sect. 3.4 (a block-coordinate posterior estimate, not a strict joint
  MAP); the docs should say so. Both halves of the alternation use one
  likelihood (S_meas). The state step takes its mode in (ln scale, s,
  w); the CRI step takes posterior summaries over the bounded grid (mean
  RRI, median IRI_ref). The fixed point is therefore self-consistent,
  but it is not the minimum of a single cost.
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
| ln(scale) | concentration scale, all PSD bins | N(0, 2.0^2), near-flat **[review]** | scattering amplitude |
| s | counting-efficiency slope, optical-sizer bins above D0 = 0.2 um: dN/dlogDp x (D/D0)^s | N(0, 5.0^2), near-flat **[review]** | scattering spectral tilt |
| RRI | real RI, spectrally flat | uniform on the grid (1.47-1.56) | prior-bound (E2) |
| IRI_ref | imaginary RI at lambda_ref = 532 nm | grid (as V7) | absorption amplitude / SSA |
| w | IRI spectral slope: k(lambda) = IRI_ref (lambda/532)^(-w) | N(0, 1.0^2) **[proposed sigma]** | absorption spectral shape |
| kappa | hygroscopicity on the same state (R5) | grid (as V7, floor -0.10) | wet/dry enhancement |

Not fitted, held at their calibration priors and carried as uncertainty
(R3): diameter shift (sigma_lnD 0.05 primary / 0.10 fallback with the RI
remap on), impactor D50 (10%), steepness (gsd x1.09), density
(0.2 g cm-3). Do not add fitted modes without a channel to constrain
them.

**[review] Why near-flat.** The priors on scale and slope are
regularizers for degenerate or noisy windows, not statements about the
sizer. The first values (0.5 and 1.0, from `PSD_FIT_STATE_PLAN.md` R1)
were too tight: the per-channel calibration term in S_meas is about 8%
on the 450/700 tilt, comparable to a slope prior of 1.0 (10-19% tilt in most configs),
so the fit split the difference. On SEAC4RS UHSAS it halved the slope
(-0.59 against -1.11), left 450 nm 4.7% low and 700 nm 2.2% high, and
put no window over the slope flag. With 2.0 and 5.0 every scattering
channel is within 1% on SEAC4RS and the slope flag fires on 40% of UHSAS
windows. Sizer plausibility is judged by the R8 z-scores, not by these
priors.

### 3.2 PSD state, order of operations

archived window PSD -> optical-sizer RI remap at the candidate CRI (as
V7) -> impactor penetration weighting -> x scale (all bins) -> x
(D_nom/D0)^s on optical-sizer bins with D_nom > D0 only (nominal bin
diameters, so the mode does not change with the CRI). Bins at or below
D0, and all SMPS bins, get the scale alone.

- **Hinged slope, D0 = 0.2 um (closed 2026-12-07, Sect. 11).** The
  slope acts only above D0, one constant in code for every sizer and
  campaign. The scattering does not constrain the sizer below about
  0.2 um, so a power law extended down there is pure extrapolation (it
  multiplied SEAC4RS UHSAS counts at 0.12 um by 3.3; hinged, they get
  the scale, 1.9). On all nine V6 files the hinged slope fits the same
  (residual equal to within 0.001), with fitted slopes within about 5%
  and tilt per unit slope within 8% of the plain power law
  (`scripts/fit_state_checks.py`, D6), so the R8 reference sigma (0.4)
  stands. D0 is therefore a physical choice (where the correction
  starts), not a pivot tuned to decorrelate scale and slope; their
  correlation is carried by the joint covariance, and the amplitude
  diagnostic is pivot-independent.
- T5b verifies this choice; it no longer decides it.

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

1. **State step.** At the current (RRI, IRI_ref), Gauss-Newton for
   (ln scale, s, w) against the dry scattering and absorption channels,
   under S_meas ONLY, with the Sect. 3.1 priors (extends
   `_iterated_map`). **[review]** The R3 modes must not be in this
   covariance. They are not part of the state, so letting them explain
   part of the residual leaves the modeled channels off the measurements:
   with them in, modeled scattering on SEAC4RS LAS is 14-16% low at every
   channel (95% of windows more than 10% off), and 6-8% high at 550 and
   700 nm on SEAC4RS UHSAS. They enter the uncertainty instead (Sect. 4).
   Do not weight by the per-window noise alone either: the 700 nm channel
   is 2-3 times noisier, and the whole curvature misfit lands on it (-9%
   on ACTIVATE 2022, -11% on DISCOVER-AQ 2013TX).
2. **CRI step.** On the adjusted PSD, the ISARA grid search for (RRI,
   IRI_ref) with w fixed, under S_meas ONLY, the same covariance as the
   state step (Q1, decided 2026-12-07). The R3 modes are not
   marginalized here; they enter only through Sect. 4. Estimators as V7
   (posterior-mean RRI, continuous posterior-median IRI_ref, quadrature
   weights). Reasons: one likelihood in both halves of the alternation;
   no R3 signatures (D rows) to recompute inside the loop; and no way to
   count R3 twice, once in the grid posterior and again in Sect. 4. In V7
   the marginalization was what made IRI follow the
   absorption-to-scattering ratio instead of the absorption amplitude;
   the fitted scale now does that job. The change makes no measurable
   difference to the fixed point: with and without R3 in this step,
   IRI_ref agrees within 1% in the median and about 2% window to window,
   RRI within 0.002 in the median and 0.003 window to window, and the
   grid-posterior sd of IRI_ref is the same
   (SEAC4RS UHSAS and LAS, ACTIVATE 2022; flat IRI, 4-node RRI grid,
   59-98 windows; `scripts/v8_cri_step_checks.py`).
3. Stop when |delta ln scale| < 0.005, |delta s| < 0.01, |delta w| < 0.01,
   |delta RRI| < 0.001 and |delta IRI_ref| < 1% (the chi2-wmean estimate
   is continuous, so "unchanged on the grid" needs a tolerance
   **[review]**), or after N_max = 6 iterations. Non-convergence sets a
   flag bit (Sect. 5) **[proposed thresholds]**.
4. **Kappa step, once, after convergence.** Kappa fitted on the converged
   state (ratio objective unchanged), so the modeled enhancement at the
   wet wavelength reproduces the synthesized target. **[review]** Kappa
   does not enter the dry channels, so it does not belong in the loop.

At convergence the modeled dry scattering and absorption reproduce the
measured channels within what the degrees of freedom allow (Sect. 3.5);
T2 checks that the result does not depend on the starting CRI. The R3
signatures (D rows) are needed in two places only: the starting CRI
(Q2, below) and the joint covariance of Sect. 4, evaluated once at the
converged state.

**ISARA gates and start point (Q2, decided 2026-12-07).** ISARA's
internal acceptance gates (`Retr_CRI`: no CRI unless min chi^2 <= 1,
`ISARA.py:602`; `Retr_kappa`: the same at line 822) must not fire inside
the alternation; the V8 gate is Sect. 3.5. Add an ISARA option that
skips them and always returns the posterior estimate, and split the
`Retr_PSD` call into separate CRI and kappa calls (CRI step inside the
loop, kappa step after it). Windows without a V7 CRI (V7
`retrieval_qc_flag = 2`, e.g. 267 on SEAC4RS UHSAS) start at the RRI
grid's prior centre with IRI_ref from the gate-free grid minimum.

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
  window. Flagged windows are released with their products (decided, Sect. 11).
- KORUS-AQ fits exactly and has no internal check; say so in its notes
  and set the exact-fit bit.

**[review] This gate does not fail on scattering.** After the
two-parameter fit the residual chi^2 of the scattering channels under
S_meas (1 degree of freedom) has median 0.1-0.8 and maximum 2.1-4.7 in
the five campaigns tested, against a 99.9% quantile of 10.8; the
curvature term makes it weaker still. Only non-convergence and the third
absorption channel can fail a window. Quality control therefore rests on
the flags, and windows V7 rejected for spectral inconsistency will pass.
Decided (Reed, 2026-12-07): accept this; no hard failure on scattering.
T3 reports how many V7-failed windows now pass, with their flag bits.

## 4. Uncertainty (R7)

Sigma of every modeled product, and of IRI_ref, w and kappa:

- the JOINT Laplace covariance, under the measurement covariance, of the
  fitted parameters (ln scale, s, w, IRI_ref, kappa) AND the R3 modes,
  each with its own prior (R3: calibration priors; RRI: the uniform-grid
  variance), contracted with the product sensitivities to all of them;
- plus, for scattering at unmeasured wavelengths only, the curvature
  residual (below).

**Curvature term (Q3, decided 2026-12-07).** Computed inside the
pipeline, not set in config: for every window with three scattering
channels, one extra state-step fit with the 550 nm channel withheld,
predicting it from 450 and 700 nm. The term is the rms relative
prediction error over the retrieved windows of each campaign x optical
sizer (`psd_optical_sizer`), applied in a second pass to the sigma of
modeled scattering at unmeasured wavelengths, and recorded in the
variable attributes. Scattering only: for absorption, w and its sigma
already carry the spectral shape. Configurations with two scattering
channels (KORUS-AQ) have no hold-out; they carry no curvature term and
say so in the attributes. T4 reports the same numbers, so it becomes a
by-product of the run.

**Grid posterior and the joint covariance (Q1).** The CRI step's grid
posterior is conditional on the fixed state and on the R3 modes at 0.
Its width is therefore not the sigma of IRI_ref or of RRI by itself: the
joint covariance supplies the contributions of the scale, the slope, w
and the R3 modes, and R3 is counted there once. For IRI_ref, whose
posterior is one-sided near zero, the symmetric Laplace conditional
variance (1 / H_ii at the reported state, H the joint precision) is
replaced by the grid-posterior variance v_grid before contracting:

    C' = C + (v_grid - 1 / H_ii) e_i e_i'      (e_i: IRI_ref unit vector)

This keeps the correlations of IRI_ref with every other parameter, stays
positive semidefinite for any v_grid >= 0, and leaves C unchanged where
the grid posterior is Gaussian. **[review, proposed]**

v_grid is the grid-posterior variance of IRI_ref CONDITIONAL on RRI
(same quadrature weights w):
v_grid = Var_w(IRI_ref) - Cov_w(IRI_ref, RRI)^2 / Var_w(RRI). The plain
marginal variance would already contain the RRI-induced spread, which C
counts again through its RRI terms. **[pre-build review, adopted
2026-12-07]**

**[build note]** The joint Laplace covariance is evaluated at the
reported state, i.e. with the R3 modes held at 0, not at the joint mode
of fitted and R3 modes. The difference is a small approximation covered
by E1; `THEORY.md` states it.

**[review]** Do not add the R3 modes separately, at prior width through
their direct sensitivities, on top of the fitted-parameter covariance.
Fitted and unfitted modes are strongly anti-correlated in the joint
posterior (a diameter shift is undone by the scale), and the separate
sum double counts: it gives 25-58% on modeled Sc550 where the joint
posterior gives 6.5-7.4% and the measurement sigma is 8-9%. The V7
machinery (one Laplace covariance over all modes) is already joint; keep
that structure and change only which modes are fitted and their priors.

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
| `psd_correction_slope` (+ sigma) | fitted s; attributes state that it acts on optical-sizer bins above D0 = 0.2 um |
| `psd_correction_amplitude` | pivot-independent: modeled dry Sc550 of the fit state / of the archived PSD at the same (converged) CRI (R8). Approximately the inverse of the V7 `scattering_dry_closure_ratio` at 550 nm, up to the curvature residual; the attributes say "approximately" |
| `psd_correction_amplitude_z`, `psd_correction_slope_z` | z-scores against the fixed reference sigmas 0.25 on ln(amplitude) and 0.4 on the slope, the same for every campaign and sizer (decided) |
| `fit_residual_chi2`, `fit_dof` | residual at convergence and its degrees of freedom (Sect. 3.5) |
| `fit_quality_flag` | bitmask, Sect. 5.4 |
| `coarse_scattering_fraction` | Supermicron share of scattering from the APS (LAS on ACTIVATE); fill where no coarse sizer (T6). Definition (Q4, decided 2026-12-07): Mie at 550 nm, at the window's CRI, on the coarse sizer's PSD weighted by (1 - P(D_aero)), with P the retrieval's own log-logistic impactor penetration, i.e. exactly what the impactor removes under the retrieval's model, so partly transmitted bins are neither double counted nor dropped; divided by that plus the modeled dry scattering. Total-inlet runs (no impactor) use a hard cut at 1 um aerodynamic as the definition of supermicron. Aerodynamic/geometric conversion with the config density (`impactor_rho_gcm3`), both for the APS (aerodynamic) and for the ACTIVATE LAS (optical diameter; 1 um aerodynamic is about 0.75 um geometric, inside the retrieval PSD range). Density, source sizer and definition in the attributes |

### 5.4 `fit_quality_flag` bits

1 large correction, amplitude (|z| > 3); 2 large correction, slope
(|z| > 3); 4 PSD fit prior-limited (posterior sd / prior sd > 0.7 for
scale or s **[proposed threshold]**); 8 exact fit (no degrees of
freedom); 16 coarse share above ~10% (T6); 32 alternation did not
converge; 64 IRI slope prior-limited (same ratio for w); 128 extreme IRI
slope (|w| > 3 prior sigmas) **[proposed]**.

**[review]** w gets its own bits. It is prior-limited in most
weak-absorption windows (Sect. 3.3), so sharing bit 4 would set that bit
nearly everywhere; and an extreme w is how PSAP spectral artifacts (blue
absorption with red absorption at or below zero) will show up now that a
flat IRI no longer fails them.

Expected rates from the smoke test: slope bit on roughly half of SEAC4RS
UHSAS windows (unpenalised fits: 49% plain power law, 59% hinged; 40%
for the plain law with the Sect. 3.1 priors under S_meas; per-flight
median 2.0-4.8 sigma, highest on the last two UHSAS flights), 6% on DISCOVER-AQ 2014, at most 2% elsewhere; amplitude bit at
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

- New (`IsaraConfig`): `fit_scale_prior_ln` (2.0), `fit_slope_prior`
  (5.0) **[review]**, `iri_slope_prior` (1.0), `iri_ref_nm` (532),
  `fit_max_iter` (6).
- The R8 reference sigmas (0.25, 0.4) and the 3-sigma threshold are
  module constants, not config, so no campaign can tune them.
- `n_scale_sigma` and `fallback_n_scale_sigma` stay **[review]**: they
  are no longer a prior on the fitted scale, but the starting CRI
  (Sect. 3.4, V7-style marginalization of all nuisances) and the T0
  identity configuration both need them. `sizing_residual_lnd` and
  `fallback_sizing_residual_lnd` remain (R3 uncertainty).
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

- **T0 Identity.** Implement the state step over a list of modes, each
  with a prior and a fitted / held switch. With the V7 mode set (linear
  concentration scale, diameter shift, impactor D50, steepness and
  density, all fitted under N(0, I)), slope and w disabled and one pass,
  it reproduces the V7 fit state to numerical precision. **[review]** The
  earlier wording (slope and w off, scale prior at its V7 width) cannot
  pass: V7 fitted five modes including the diameter shift, and its scale
  was linear, not logarithmic. **[build note]** Identity also needs the
  V7 data covariance (S_meas + C_yy, the CRI-posterior spread) and V7's
  impactor parametrization in the mode list.
- **T1 Synthetic recovery.** Windows simulated from real PSDs with known
  scale, slope and w, draws of the R3 modes and measurement noise. Judge
  the products: f(RH) at 90 and 95%, scattering and absorption at
  unmeasured wavelengths. 1-sigma coverage near 68%. **[review]** Add a
  case the fitted family cannot represent, a step loss of counts above
  0.4 um as on the SEAC4RS LAS, and report the product errors against
  the stated sigmas. The same-family case only tests self-consistency.
- **T2 Consistency.** Converged state reproduces measured scattering,
  absorption and wet enhancement; no dependence on the starting CRI.
  Tolerances **[review, proposed]**: refitting with the scale and slope
  priors ten times wider changes no modeled scattering channel by more
  than 1% (the priors are not biting); each scattering channel is within
  the campaign's curvature residual (Sect. 2); absorption channels within
  1 measurement sigma (w is prior-bound in weak absorption); wet
  enhancement within 0.5%.

On every campaign config (T3, T4, T5b), and where applicable (T5, T6):

- **T3 Cross-campaign parameters.** Per flight x sizer: scale, slope and
  w distributions, flag rates, residual, and the shift of IRI, SSA and
  kappa against V7 with the cause of each stated. Confirms the Sect. 3.1
  prior widths. Report w separately for strong- and weak-absorption
  windows (is the prior mean of 0 where the data put it?). **[review]**
  Also the number of windows that failed the
  V7 gate and pass in V8, with their flag bits (Sect. 3.5).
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
  against the APS above 0.56 um and the SMPS overlap (0.1-0.25 um). The
  slope is already hinged at 0.2 um (Sect. 3.2), so below that this
  tests the scale alone. Report where the adjusted PSD agrees worse than
  the archived one; it is a finding for the campaign notes, not a
  trigger for redesign in V8.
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
  `Retr_CRI`, `Retr_kappa` and `humidified_optics`; option to skip the
  internal min-chi^2 gates; CRI and kappa callable separately (Q2) (own
  branch, merged before the ASCENT changes).
- `uncertainty_propagation.py`: state step (scale, s, w) over a mode
  list with per-mode prior and fitted / held switch (T0), CRI step
  under S_meas (Q1; R3 rows only for the starting CRI and the joint
  budget), joint R7 budget with the grid-variance substitution for
  IRI_ref (Sect. 4), curvature term, KORUS fix.
  Becomes the home of the alternation, or move it to a new
  `fit_state.py` **[proposed]**.
- `isara_bridge.py`: adjusted PSD and w into the CRI step; per-window
  state passed between steps.
- `run.py`: the alternation inside the retrieve stage; state
  checkpointed with the bundle; second pass for the curvature term
  (Sect. 4) after all windows of a campaign are fitted.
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

## 11. Decisions and open choices

Nothing is open as of 2026-12-07.

### Closed 2026-12-07 by Claude at Reed's request

Clear-cut or low-impact items, each easy to reverse; say so if one
should be reopened. Old item numbers in brackets.

- **Scale and slope priors [1].** 2.0 and 5.0 (Sect. 3.1). T2 checks
  that they are not biting; no further review needed.
- **Hinged slope and D0 [3, 10].** Slope acts only above D0 = 0.2 um,
  one constant in code (Sect. 3.2). Same fit as the plain power law on
  all nine files, without extrapolating the correction to sizes the
  scattering cannot see.
- **IRI slope prior [4].** N(0, 1.0^2), centred on a flat IRI. It only
  matters where absorption is too weak to show its own spectral shape,
  and there the sigma carries it. T3 reports w for strong- and
  weak-absorption windows so the centre can be revisited later.
- **`scattering_dry_closure_ratio` [5].** Dropped.
  `psd_correction_amplitude` is its inverse at 550 nm, and its
  attributes say so.
- **Four quantities in every state [6].** Yes: scattering, absorption,
  extinction and SSA, dry, wet and ambient.
- **Adjusted-PSD outputs [7].** `effective_radius_fit`,
  `dndlogdp_wet`, `dndlogdp_ambient` and `surface_beyond_grid_*` are
  dropped. The humidified PSDs are the archived PSD regridded after
  growth, so a user can rebuild them from `dndlogdp` and the growth
  factors, which stay; the growth-factor comments say so.
- **V7 grid diagnostics [8].** `cri_min_chi2`, `cri_n_accepted`,
  `*_accepted_std`, `kappa_min_chi2`, `kappa_std` dropped, replaced by
  `fit_residual_chi2`, `fit_dof`, the flags and the full-budget sigmas.
- **Thresholds [9].** Adopted as written: gate at the 99.9% quantile of
  the residual chi^2 (Sect. 3.5), convergence tolerances and N_max = 6
  (Sect. 3.4), prior-limited at posterior / prior sd > 0.7 (Sect. 5.4).
  They are engineering defaults; T3 reports how often each fires.
- **RI remap [11].** Uses IRI_ref, as V7.
- **T2 tolerances, coarse-fraction definition, the two w bits [13].**
  Adopted (Sect. 7, 5.3, 5.4). The coarse-fraction definition was
  revised under Q4 below.

### Decided by Reed after the pre-build questions (2026-12-07)

- **Q2.** ISARA's internal min-chi^2 gates are skipped inside the
  alternation; `Retr_PSD` is split into CRI and kappa calls; windows
  without a V7 CRI start at the grid prior centre (Sect. 3.4).
- **Q3.** The curvature term is computed in the pipeline from a
  hold-out-550 fit per window, per campaign x optical sizer, applied to
  scattering only in a second pass (Sect. 4).
- **Q4.** The coarse fraction uses the (1 - P(D_aero)) complement of the
  retrieval's impactor penetration; total-inlet runs use a 1 um
  aerodynamic cut (Sect. 5.3).
- **Q1.** The CRI step uses S_meas only, the same covariance as the
  state step; the R3 modes enter only through the joint covariance of
  Sect. 4 (Sect. 3.4). Proposed by Reed, confirmed by a numerical check
  (`scripts/v8_cri_step_checks.py`). The grid-variance substitution for
  IRI_ref in Sect. 4 follows from it and is a proposal adopted as
  written.

### Decided by Reed (2026-12-07)

- Windows carrying a large-correction bit are released: modeled
  products are written for every retrieved window, and users filter on
  `fit_quality_flag` or the z-scores. No product is set to fill because
  of bits 1 or 2. (Roughly half of the SEAC4RS UHSAS windows carry the
  slope bit, including most of the last two UHSAS flights.) The file
  comments for the flag and the campaign notes must say so.
- The gate does not fail on scattering (Sect. 3.5); the flags carry
  quality control, with the V7-failed / V8-passed count reported in T3
  [12].
- Large-correction flag at 3 sigma against reference sigmas 0.25
  (ln amplitude) and 0.4 (slope), the same for every campaign and sizer.
- The APS is not a retrieval input; DISCOVER-AQ 2013TX stays total-inlet.

## 12. Build order and effort

1. ISARA per-wavelength IRI + identity tests (~0.5 day).
2. State step, CRI step, kappa on state, alternation; T0-T2 (~2.5 days).
3. R7 uncertainty, curvature term, KORUS fix (~1 day).
4. Export changes, flags, coarse share, config, docs (~1.5 days).
5. Runs on all nine configs; T3-T6 and write-up per campaign
   (~2-3 days). Release gate: T0-T2 pass, T3/T4 reviewed per campaign, T5
   reviewed for SEAC4RS (it is the test of the correction) **[review]**.

Total ~8 days.

## 13. As built (2026-12-07)

Deviations from and additions to the text above, found while building:

- **Interpolated sizer remap.** The state uses the optical-sizer RI remap
  interpolated bilinearly between the four bracketing grid candidates
  (`sizing_correction.interpolate`), not the nearest candidate. With the
  nearest candidate the alternation cycled (period 2-3, RRI +-0.0015) when
  the CRI sat between grid nodes, which on SEAC4RS is the norm (RRI 1.515,
  between 1.51 and 1.52): 84 of 448 test windows did not converge. The
  ISARA grid search itself keeps its exact per-candidate remap.
- **RRI secant acceleration; convergence on distance, not step.** RRI is
  prior-bound, so the CRI step closes only ~10% of the gap to the fixed
  point per pass, and a step below 0.001 is not convergence: starts from
  1.48 to 1.55 stopped at RRI 1.502-1.524 (T2 failed on the amplitude
  diagnostic, 1.00-1.08; products within 0.05%). The RRI update is a
  secant step on the fixed-point residual, and convergence is judged on
  the estimated distance |g / (1 - f')| < 0.001. All starts now land at
  1.5110-1.5115 (amplitude 1.044 +- 0.001).
- **N_max = 15** (`fit_max_iter`), not 6: the secant needs 5-7 passes from
  far starts, and windows V7 could not retrieve (grid-centre start) up to
  ~12. With N_max = 8 the first full run left 1.9-3.6% of the ACTIVATE,
  DISCOVER-AQ 2013TX/2014 and KORUS-AQ windows unconverged, almost all
  grid-centre starts; 19 of 20 sampled converge within 15.
- Windows with fewer than 10 valid PSD bins (QC-passing windows without any
  sizer data: 125 on ACTIVATE 2022, 3 on DISCOVER-AQ 2013TX) are skipped
  with a clean reason, as V7's ValueError did; they stay
  `retrieval_qc_flag = 2`.
- The curvature term is computed over CONVERGED windows (the gate depends
  on it, so it cannot use the gate's own outcome).
- **T2 IRI-slope test** checks two regimes: with realistic PSAP sigmas w
  is shrunk toward its N(0, 1) prior and its sigma covers the truth; at
  high SNR it is recovered (w = 1.5 +- 0.1).
- **Curvature term** is applied to modeled scattering AND extinction (which
  contains it) at wavelengths without a scattering measurement, in all
  three states.
- `uncertainty_flag` bit 4 (V7 "min chi^2 near gate") is unused.
- Coarse sizers as configured: APS (aerodynamic) on SEAC4RS and DISCOVER-AQ;
  the optical LAS itself on ACTIVATE and KORUS-AQ (optical diameters,
  ACTIVATE/KORUSAQ LAS bin tables).

## 14. Validation results (2026-12-08, files from commits 0163636/1bdfd99)

Full tables: `processing_logs/v8_run_20261207/V8_VALIDATION_T3-T6.md`
(`scripts/v8_validation_report.py`) and `T1_synthetic.txt`
(`scripts/v8_t1_synthetic.py`). Regression: `compare_nc_versions.py` V7 ->
V8 with the Sect. 5 rename/drop/add map; nothing outside
`/windowed[_uncertainty]/retrievals` differs, except KORUS-AQ, whose
measurement sigmas are now complete (V7 lost them with the 450 nm bug).

- **T0, T2** pass (unit tests). **T1** (SEAC4RS PSDs, 30 windows):
  products unbiased, 1-sigma coverage 63-90% for scattering and absorption
  at unmeasured wavelengths and f(RH) at 90/95%, including the step-loss
  case the fitted family cannot represent.
- **T5 (release gate), SEAC4RS:** on 1845 windows retrieved with either
  sizer, the UHSAS and LAS fit states agree to 0.1-0.3% in ambient Sc550,
  unmeasured absorption and scattering, SSA and kappa, and 0.3% in IRI;
  the Sc550-weighted distance between the two adjusted PSDs is 3x smaller
  than between the archived ones (0.67 -> 0.24, 99.7% of windows closer).
  The V7 LAS absorption-consistency gap is gone (abs532 modeled/measured
  1.04 in both files; LAS IRI 14% below V7).
- **T5b, SEAC4RS UHSAS:** the adjusted PSD is closer to the APS at
  0.42-0.85 um (median excess 3.0x -> 1.9x; the APS undercounts at its
  small end) but further from the SMPS at 0.1-0.26 um (archived +4%,
  adjusted +2x): the scale also acts below the 0.2 um hinge. A finding,
  not a V8 redesign trigger. [Corrected 2026-12-08: the products DO see
  those sizes. In the fit state D <= 0.2 um carries ~10% of Sc550, ~21% of
  Abs532 and ~29% of volume. The scale is the factor at the hinge,
  extrapolated there by the power law from ~0.3-0.5 um, where the data pin
  it. Archived UHSAS and LAS both match the SMPS at 0.14-0.26 um to within
  10%. An anchored test (factor 1 at D <= 0.2 um, exp(a x + c x^2) above,
  x = ln(D/0.2 um), 100 matched windows) moves scattering products, SSA
  and kappa by < 1% / <= 0.002, but IRI by +8.6% (UHSAS) / +2.5% (LAS)
  and unmeasured abs450 by -4%; residual chi2 0.13 -> 0.9 (1 dof); T5
  IRI agreement 1.000 -> 1.05. Open decision.]
- **T3, gate and coverage:** 97-100% of attempted windows pass; failures
  are PSAP artifacts (ACTIVATE 2022: median absorption ~59 Mm-1 at ~10
  Mm-1 scattering; ACTIVATE 2021: 96% negative absorption) and DISCOVER-AQ
  2014 windows with an inconsistent 550 nm nephelometer channel. Windows
  V7 rejected and V8 releases: 142-3090 per campaign (e.g. ACTIVATE 2022
  2542, DISCOVER-AQ 2014 3090), most carrying bit 64 and many bit 2.
  Slope bit (|z| > 3): 52% SEAC4RS UHSAS, 66% DISCOVER-AQ 2014, 22-28%
  ACTIVATE 2021/2022, <= 10% elsewhere; amplitude bit 12-17% on ACTIVATE
  2021/2022, <= 3% elsewhere.
- **Shifts against V7 (matched windows):** IRI 0.79-0.94x where the PSD
  is scaled up (amplitude > 1), 1.04-1.13x on KORUS-AQ and ACTIVATE 2020
  (amplitude ~0.9-1.2); SSA550 +0.005 to +0.017; kappa within +-0.01;
  RRI within +-0.002. Cause: IRI now sets absorption per unit volume of
  the adjusted PSD, and the V7 linear marginalization had under-counted
  the amplitude correction.
- **T4 curvature:** Mie on the adjusted PSD predicts the held-out 550 nm
  better than a power law on SEAC4RS (1.5% vs 3.1-3.3%) and DISCOVER-AQ
  2013CA (1.2% vs 3.2%), worse on ACTIVATE 2021/2022 and DISCOVER-AQ
  2013TX (5.7-6.1% vs 2.2-3.3%, a systematic +5.6 to +6.1% bias at 550).
  Cause not yet found (per-channel nephelometer calibration vs PSD shape).
  Curvature terms: 1.0-3.1% (SEAC4RS, 2013CA), 5.2-8.5% (ACTIVATE,
  2013TX), 25% DISCOVER-AQ 2014 UHSAS (flights 07-31, 08-06, 08-07: the
  power law misses 550 by the same 20-27%, so the channel, not the fit).
- **T6 coarse share:** 1-4% (SEAC4RS, DISCOVER-AQ, KORUS-AQ median 7.5%),
  17-18% on ACTIVATE (marine, sea salt; bit 16 on 71-82% of windows).
- Ambient Sc550 modeled / gamma-synthesized: 0.995-1.033 in every file
  except DISCOVER-AQ 2013CA (0.952), inherited from V7 (enhancement ratio
  0.946 there too): the gamma power law and kappa-Kohler extrapolate
  differently from 80% to ambient RH where f(RH) is large (~1.33), plus
  within-window RH variability (r = -0.38).
- KORUS-AQ has 0 degrees of freedom (2 scattering, 2 absorption channels):
  exact fits (bit 8), no curvature term, no internal check.
