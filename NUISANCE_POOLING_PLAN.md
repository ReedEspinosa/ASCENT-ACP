# Plan: flight-level pooling of the PSD nuisance amplitudes (theta)

Drafted 2026-12-03 (Reed + Claude). Status: **NOT TO BE BUILT.
Superseded 2026-12-07 by `PSD_FIT_STATE_PLAN.md` (per-window fit of
amplitude and tilt); this file is kept for the review evidence in
Sect. 0.** Earlier status: reviewed 2026-12-03, on hold behind gates
G0a-G0e, not implemented. Target was
V8, after V7 (sizer flag, nonlinear fit state, `channel_measured`)
ships. Decided in discussion: pool per flight x optical sizer; do NOT
use a short-timescale (Kalman/RTS) smoother.

## 0. Review 2026-12-03: findings and pre-implementation gates

Conceptual review with small tests on SEAC4RS V6 (no reruns; published
netCDF variables, `cov_parts`, the sizer RI remap and the table engine).
Reproduce with `python scripts/pooling_plan_checks.py` (~2 min). Flight
used for the Fisher tests: 2013-08-19 (index 7), 200 windows per sizer.
Sections 1-9 below are the original draft, unchanged except where marked
"[review]".

### Findings

**F1. With the sizer RI remap on, dry scattering barely responds to RRI,
so no treatment of theta can make RRI retrievable.** Sect. 3 assumes RRI
and the lnD/N shifts move the amplitudes the same way. That is the
Mie-only picture. Every config has had `sizing_correction: true` since
2026-09-01: a higher candidate RRI also remaps the optical-sizer bins to
smaller diameters, and the two effects cancel (an OPC and a nephelometer
are both scattering measurements).

| | UHSAS | LAS |
|---|---|---|
| change in calculated Sc550 from RRI 1.47 to 1.56 (% of its value at 1.52), with remap | +4.5% | -1.3% |
| same, Mie only | +30% | +34% |
| per-window sigma_RRI, V7 prior, with remap | 0.41 | 0.27 |
| per-window sigma_RRI, ALL nuisances known exactly, with remap | 0.15 | 0.23 |
| same two rows, Mie only | 0.069 / 0.019 | 0.156 / 0.038 |

The uniform-grid posterior sd is 0.026 and stays 0.026 in every remap
row. The Mie-only rows match `RRI_INFORMATION_CONTENT.md` (0.067-0.078
production, 0.017-0.026 instrument-only), so the Fisher numbers in that
document describe the forward model without the remap and overstate how
close the method is to RRI sensitivity. Consequence here: "within-flight
RRI variation becomes constrained" (Sect. 3) cannot happen in a
sizing-corrected run, and G5 and the RRI part of G6 cannot pass. Verified
on SEAC4RS only; the physics is generic for a 633 or 1054 nm sizer
against a 450-700 nm nephelometer.

**F2. Pooled theta_f is driven by persistent spectral residuals, not by
amplitude, and claims precision it does not have.** 200 windows overwhelm
the N(0, 1) priors, and S_meas is treated as independent between windows
although its relative terms are calibration errors that do not average
down. UHSAS, 2013-08-19: amplitude closure is 0.98, but the calculated
spectrum is tilted (ln(closure450/closure700) = -0.12; campaign flight
medians -0.09 to -0.21). One linear pooling step returns theta_f of
about lnD -0.9 to -1.5, N +3.4 to +4.1, D50 -2.2 to -3.1 prior sigmas
(i.e. -4 to -8% diameter, +34 to +41% concentration, -22 to -31% impactor
cut) with claimed sd 0.28 / 0.39 / 0.72. A flight-constant +3% / -3%
calibration tilt between 450 and 700 nm, well inside the nephelometer's
own per-channel sigma, moves theta_f by (-0.8, +1.9, -0.7) sigma. The
flat-prior CRI offset lands at dRRI_f = -0.10 on both sizers, outside the
grid, and nothing checks it.

**F3. The algorithm as written would not deliver RRI contrast even under
the Mie-only model.** Step 5 hands each window a marginal prior. If
Sect. 3 works, that prior is at prior width along any direction the
flight-mean CRI can mimic, so the per-window RRI posterior is as flat as
in V7; the contrast information lives in the correlation between windows,
which a per-window prior discards. Also P_f - A_w is not a valid
leave-one-out after the Schur complement (subtract in the augmented
system, then marginalize). Not tested numerically for a Mie-only config:
with a flat per-window RRI prior, Sigma_delta along the amplitude
direction is set by assumption, because estimating it at the reported CRI
assigns all real RRI variance to delta.

**F4. Half of the within-flight component is common to both sizers, so it
is not a sizer nuisance.** On 1583 windows (10 flights) retrieved with
both the UHSAS and the LAS spectrum, the flight-demeaned ln closure
anomalies correlate at r = +0.43; the common part is 36% of the UHSAS and
51% of the LAS within-flight variance. The altitude dependence is
entirely in the common part (r = -0.57, about -3 to -4% per km; UHSAS
minus LAS vs altitude r = -0.05). Candidates are on the nephelometer or
sampling side or in the aerosol itself (coarse tail above the grid top,
impactor cut vs pressure, drying, shape), not pressure-dependent sizing.
Q5's beta ln(p) term on theta0 per sizer is therefore the wrong home for
it, and delta_w per sizer would fit one signal twice.

**F5. The closure anomaly is not RRI.** Explaining the within-flight
closure anomalies with RRI would need excursions beyond the grid
half-width in 13-30% of windows even at Mie-only sensitivity, and is
impossible with the remap. Its within-flight correlation with PI-Neph
RRI (532 nm) is -0.30 (UHSAS) / -0.20 (LAS) and falls to -0.16 / -0.07
once the shared altitude dependence is removed.

### Addendum 2026-12-07: findings for the "fit, then calculate" goal

Goal restated by Reed: good scattering and absorption at every output
wavelength, dry and ambient, from a PSD adjusted along its known error
modes to agree with the measurements. Tests: `python
scripts/fit_state_checks.py` (~3 min; SEAC4RS V6, 108 UHSAS and 187 LAS
windows across all flights for F6 and F8). The same script takes any
campaign's netCDF; results for all nine V6 files are in
`PSD_FIT_STATE_PLAN.md` Sect. 7.

**F6. The products do not need the PSD to be determined.** Fractional
change of each product, expressed as a model ratio to a measured anchor,
per +1 prior sigma of the lnD shift (UHSAS / LAS), with kappa re-fit to
the measured f(RH = 80%) at 550 nm: Sc470/Sc450 +0.5 / +0.9%, Sc532/Sc550
-0.4 / -0.6%, Ab700/Ab532 +0.7 / +0.7%, f(90%) -0.3 / -0.5%, f(95%)
-1.0 / -1.8%, f(80%) at 450 or 700 relative to 550 within 0.4%,
absorption enhancement at 80% -0.4 / -1.2%. The concentration scale
changes none of them; impactor terms at most 0.5%; RRI +-0.03 at most
1.2%. Only two things move: the spectral tilt Sc450/Sc700 (-4.6 / -8.2%
per sigma lnD), which is measured, and kappa itself (+2 / +5% per sigma
lnD, +8% per +0.03 RRI), which is therefore an effective value
conditional on the RI prior. Not tested: wavelengths outside 450-700 nm
and angular quantities, where the attribution should matter more.

**F7. PSD diversity within a flight does not identify the error mode.**
The lnD sensitivity of Sc550 varies by only 1-7% between the windows of
a flight (sd 0.006-0.013 on 0.20 for the UHSAS, 0.005-0.023 on 0.44 for
the LAS). Regressing ln(measured /
calculated) on it, with free intercepts per wavelength, gives a lnD
shift of -6.1 to +4.3 sigma (UHSAS, 9 flights) and -6.1 to +3.5 sigma
(LAS, 16 flights), uncorrelated across flights with the amplitude-implied
value (r = -0.23 / +0.21). The LAS amplitude bias is stable on every
flight (+0.7 to +1.3 sigma if all blamed on lnD), so the scatter is the
method, not the instrument: the lever arm is short and the sensitivity
covaries with altitude (r down to -0.76), which carries its own closure
trend (F4).

**F8. Three scattering channels support two PSD-side numbers per window:
amplitude and tilt. Any two-parameter correction fits them.** Spectral
residual (rms, ln units) after the fit:

| model | UHSAS | LAS |
|---|---|---|
| scale only | 0.055 | 0.022 |
| scale + lnD shift | 0.007 (lnD -3.1 sigma, scale x1.81) | 0.006 (lnD +0.5 sigma, scale x1.34) |
| scale + counting-efficiency slope s, bins x (D / 0.2 um)^s | 0.007 (s -1.2, scale x1.78) | 0.006 (s +0.4, scale x1.34) |

The two tilt modes are indistinguishable from the optics, and by F6 the
choice barely matters for the products. The V7 priors (lnD 1 sigma = 5%)
do not allow the -3 sigma the UHSAS tilt needs, which is why
`scattering_dry_fit` keeps a 0.93 / 1.03 residual at 450 / 700 nm. Signs
agree with the sizer intercomparison (UHSAS too many large particles,
s from -0.8 on 08-14 to -1.9 on 09-02, not monotonic; LAS too few). Per flight the LAS pair is stable (s +0.3 to +0.8
on 15 of 16 flights, scale 1.1-1.9).

Reading: fit per window an amplitude and one tilt mode (plus IRI and
kappa), keep the other modes at their priors as uncertainty, and
calculate every product from that state. Pooling is not needed for
identifiability; its remaining use is as a prior for windows with
missing channels and as the flight summary. Validation must use held-out
data: NOAA CRDS dry extinction at 405 / 532 / 662 nm and the AOP
humidified extinction already in `/observations/optical`, and
leave-one-wavelength-out fits.

### Gates before any implementation (in order)

- **G0a Information ceiling (blocking).** Per campaign config, with the
  production remap, compute the Sc550 response across the RRI grid and
  the per-window sigma_RRI with theta fixed. If the ceiling exceeds the
  grid-uniform sd (0.026), remove every RRI expectation from this plan
  (Sect. 3 consequence, G5, G6 RRI) and from the output comments in
  Sect. 6. SEAC4RS: fails (0.15 / 0.23). Also redo the Fisher tables in
  `RRI_INFORMATION_CONTENT.md`, including the backscatter case, with the
  remap in the RRI signature.
- **G0b Purpose (blocking).** With RRI out, write down which exported
  product pooling improves and for whom. Pooling goes ahead only if it
  beats the two-pass recentred prior of Sect. 0 "Simpler routes" on G4
  (held-out closure at a wavelength or state not used in the fit).
- **G0c Flight-common error floor (blocking for any pooling).** Split
  S_meas into a per-window part (white noise, zero floor) and a
  flight-common part (both halves of the relative calibration terms); the
  common part enters a pool once, not n times. Acceptance on a synthetic
  flight: a +3% / -3% 450/700 tilt and a 5% common scale error each move
  theta_f by less than 1 posterior sd. Replace the flat prior on the
  flight CRI offset with the grid-equivalent bounded prior.
- **G0d Model adequacy.** Per pool unit, posterior predictive check: the
  pooled-theta fit must leave spectral residuals consistent with S, and
  on dual-sizer flights the pooled-theta LAS PSD must move toward the
  UHSAS and APS at 0.3-0.9 um. A unit that closes in amplitude within 10%
  but returns any |theta_f| > 2 is flagged and keeps the N(0, I) prior.
- **G0e Attribution of the within-flight component.** Before adopting
  delta_w or a pressure term: common vs sizer-specific decomposition on
  the dual-sizer flights, and nephelometer + PSAP vs CRDS extinction
  against altitude within flights, to place the common trend on the
  nephelometer, sampling or aerosol side.

### Simpler routes to the same ends

1. **Flight summary (no new inference, ~0.5 day).** Per flight x sizer:
   median and robust spread of the closure ratio at each wavelength, lnD
   shift, concentration factor, spectral tilt, window count, in a small
   `/flight_summary` group with a QA flag. This is the calibration-drift
   diagnostic, and flight x sizer already explains 91% of the closure
   variance.
2. **Nephelometer-anchored products by ratio.** Where the aim is a
   product free of the PSD amplitude error, scale by the measurement:
   X_anchored = measured dry scattering x (X_calculated / dry calculated),
   as the kappa `ratio` objective already does. Amplitude nuisances
   cancel exactly, with no theta inference.
3. **Two-pass recentred prior (~1 day), if a pooled prior is still
   wanted.** Pass 1 as today; per flight x sizer robust median of
   theta_hat; pass 2 with the prior recentred there at a fixed, externally
   justified width, subject to G0c and G0d. No EM, no Schur complement,
   no leave-one-out (its effect is ~1/n).
4. **RRI.** Only observables with a different RI response can help:
   backscatter fraction, SMPS-vs-optical overlap, joint LAS+UHSAS
   (`RRI_INFORMATION_CONTENT.md` Sect. 4), each to be re-evaluated under
   G0a.

## 1. Problem and evidence

Every 60 s window currently estimates its own PSD nuisance amplitudes
theta (in prior-sigma units, prior N(0, I)):

| k | nuisance | effect on the PSD | 1 sigma |
|---|---|---|---|
| 0 | lnD shift | D -> D exp(theta0 sigma_lnD) | 0.05 primary / 0.10 fallback (with RI correction) |
| 1 | concentration scale | N -> N (1 + theta1 sigma_N) | 0.10 / 0.20 |
| 2 | impactor D50 | x (1 + 0.1 theta2) | 10% |
| 3 | impactor steepness | gsd x 1.09^theta3 | 9% |
| 4 | aero/geometric density | rho + 0.2 theta4 | 0.2 g cm-3 |

Each window has 5 optical channels (sca 450/550/700, abs 470/532) to
constrain 2 CRI parameters plus these 5 nuisances, so the priors do most
of the work, and the nuisance allowance in the chi^2 covariance
(S = S_meas + D'D) is what keeps the dry RRI posterior flat. But theta is
not independent between windows. SEAC4RS V6, retrieved windows, theta in
prior-sigma units:

| | UHSAS (n=1673) | LAS (n=1178) |
|---|---|---|
| between-flight share of theta_lnD variance | 61% | 41% |
| between-flight share of theta_N variance | 65% | 35% |
| within-flight sd of theta_lnD | 0.39 | 0.21 |
| within-flight autocorr. at 1 / 5 / 10 / 40 min | 0.77 / 0.51 / 0.33 / -0.04 | 0.67 / 0.39 / 0.15 / 0.07 |
| within-flight corr(theta_lnD, altitude) | 0.51 | 0.37 |

Flight x sizer explains 91% of the variance of log(dry closure ratio)
(`scattering_dry_closure_ratio`) across the campaign; per-flight UHSAS
closure drifts 0.80 -> 1.53 over the campaign while LAS sits at ~0.6
(2026-12-02 analysis, `CAMPAIGN_NOTES_SEAC4RS.md` context).

Reading: theta = (flight x sizer offset, calibration-like) + (a component
that decorrelates in 5-10 min and follows altitude). The second part is
on the profile / air-mass timescale and may be instrumental (pressure-
dependent flow or sizing) OR real aerosol change (RI, shape,
composition-dependent sizing). A smoother tuned to that timescale would
let theta absorb genuine RRI variation, which is the signal we want to
recover. Hence: pool the offset per flight x sizer, treat the rest as a
per-window deviation whose size the data estimate.

## 2. Model

For window w in pool unit f (flight x `psd_optical_sizer`):

    theta_w = theta_f + delta_w,   delta_w ~ N(0, Sigma_delta)
    theta_f ~ N(0, I)              (the existing calibration priors)

Sigma_delta is diagonal and shared across all flights of one
campaign x sizer (some flights have 5-50 windows, too few to estimate it
alone). Components:

- theta0 (lnD), theta1 (N): pooled per flight x sizer.
- theta2, theta3 (impactor D50, steepness): hardware constants; pooled
  per campaign x variant (Q2).
- theta4 (density): aerosol property; NOT pooled (keeps the N(0,1)
  per-window prior).
- Optional generic term (Q5): theta0_w = theta0_f + beta_f ln(p_w/p_ref)
  + delta, a pressure-dependent sizing/flow term. Adopt only if beta is
  clearly nonzero in several campaigns.

The per-window retrieval machinery is unchanged except that its theta
prior becomes N(mu_w, Sigma_w) instead of N(0, I) (Sect. 4). With
mu_w = 0, Sigma_w = I it reproduces V7 exactly.

## 3. The degeneracy trap (must be handled, or pooling invents precision)

The flight-mean RRI and the flight-mean lnD/N shift change the optical
amplitudes in nearly the same way; that is why the per-window RRI
posterior is flat. In the current per-window fit state the CRI posterior
spread enters the data-side covariance as C_yy, i.e. as Gaussian noise
INDEPENDENT per window. Summing 200 windows' theta information would then
shrink theta_f's uncertainty ~200x along the very direction the CRI can
mimic, implicitly pinning the flight-mean RRI to the RRI grid centroid.
That is wrong: if the true RRI is roughly constant over a flight, the
flight-mean RRI and theta_f stay degenerate and their absolute level is
set only by the calibration prior.

Mitigation (part of the design, not optional): in the pooling step,
augment theta_f with a flight-level CRI offset (dRRI_f, dIRI_f) with a
flat (very wide Gaussian) prior, built from each window's CRI Jacobian
g_w = dy/d(RRI, IRI) at its reported CRI, and marginalize it out (Schur
complement in the 7 x 7 flight system). Per-window theta information is
computed WITHOUT C_yy. Then:

- directions the flight-mean CRI can mimic stay at their PRIOR width;
- directions it cannot (spectral pattern of the lnD shift vs the CRI,
  absorption vs scattering split, within-flight covariation of the
  amplitude with AE/SSA) are constrained by all windows.

Expected consequence: within-flight RRI variation becomes constrained;
the flight-mean (and campaign-mean) RRI does not. The netCDF must say
so (Sect. 6).

[review] This section describes the Mie-only forward model. With the
sizer RI remap the premise and the expected consequence both fail (F1),
and step 5 would not deliver the contrast in either case (F3). The flat
prior on the CRI offset is unsafe (F2, G0c).

## 4. Algorithm

Outer loop inside the `retrieve` stage, k = 0..K-1 (default K = 3):

1. **Retrieve** each window with its current prior (mu_w, Sigma_w)
   (k = 0: mu = 0, Sigma = I, i.e. today's run).
   - Apply mu_w to the PSD before the CRI search (diameters x
     exp(mu0 sigma_lnD), dN/dlogDp x (1 + mu1 sigma_N), penetration from
     the mu-shifted D50/gsd). Nonlinear-exact; the per-bin RI remap still
     composes because it is defined per bin index and multiplies
     diameters.
   - Covariance S = S_meas + D_mu' Sigma_w D_mu, with D evaluated at the
     mu-shifted PSD (still at the reference CRI, as now; D varies <2.5%
     across the RRI grid, checked 2026-12-03).
2. **Window information.** At the reported CRI, run the Gauss-Newton fit
   with the window's OWN data only (no prior, no C_yy) to get the
   linearization point theta_w and
   Lambda_w = J N^-1 J', eta_w = J N^-1 (y_meas - y(theta_w) + J' theta_w),
   with N = S_meas, plus the CRI Jacobian g_w.
3. **Pool** per unit f (information form; Lambda_w may be singular):
   A_w = (I + Lambda_w Sigma_delta)^-1 Lambda_w,
   a_w = (I + Lambda_w Sigma_delta)^-1 eta_w (convolution with delta_w),
   augmented with the shared CRI offset (Sect. 3), summed with the prior
   precision I; marginalize the CRI offset; solve for the pool posterior
   (P_f, h_f).
4. **Hyperparameters.** Estimate diagonal Sigma_delta per campaign x
   sizer by EM / marginal likelihood over all pool units (method of
   moments as a starting value: within-unit variance of theta_w minus the
   mean per-window posterior variance, floored at 0.05^2).
5. **Leave-one-out priors.** For each window, remove its own contribution
   (P_-w = P_f - A_w, h_-w = h_f - a_w) and set
   mu_w = P_-w^-1 h_-w, Sigma_w = P_-w^-1 + Sigma_delta.
   This prevents the window's data from being used twice in step 1.
6. Stop when max |change of theta_f| < 0.05 sigma or k = K.

Then run the `uncertainty` stage with the final priors (Gauss-Newton fit
uses (theta - mu_w)' Sigma_w^-1 (theta - mu_w)).

Units with fewer than `pooling_min_windows` (default 20) windows, and
windows with no pool unit, keep the N(0, I) prior.

Cost: one extra retrieve pass per outer iteration (SEAC4RS V1 end-to-end
was 243 s; the uncertainty stage is ~8 min serial / ~1-2 min on 8
workers), plus negligible 7 x 7 algebra per flight.

## 5. Code touchpoints

- `config.py` (`IsaraConfig`): `nuisance_pooling = "none" | "flight"`
  (default "none" until validated), `pooling_iterations = 3`,
  `pooling_min_windows = 20`, `pooling_impactor = "campaign" | "none"`,
  `pooling_pressure_term = False`.
- `isara_bridge.build_retr_kwargs` / `observation_covariance`: accept the
  per-window prior; apply mu_w to the PSD; build S with Sigma_w.
  Requires `isara.forward_engine = "table"` (per-window shifted bins
  defeat the per-pattern LUTs of the mopsmap engine); raise otherwise.
- `uncertainty_propagation`: `_iterated_map` gains (mu, Sigma) prior;
  new `window_theta_information(item)` returning (theta_w, Lambda_w,
  eta_w, g_w) from the same state/forward functions.
- New `nuisance_pooling.py`: unit assignment (flight x
  `sizebins.window_sizer_codes`), information pooling with the CRI-offset
  marginalization, Sigma_delta estimation, leave-one-out priors.
- `run.py` retrieve stage: the outer loop; checkpoint the final priors
  with the results bundle so `--from-stage export` needs no recompute.
- `netcdf_export`: outputs in Sect. 6; group attribute
  `nuisance_pooling`.
- Tests: identity (pooling off == V7), synthetic recovery, the
  degeneracy check (Sect. 7, G1-G3).

## 6. Output (small, mostly flight-dimension)

- `/windowed_uncertainty/retrievals/nuisance_prior_mean_lnD` and
  `_conc` (flight, time): the leave-one-out prior mean the window used
  (lnD shift and concentration factor in physical units).
- `/pooled_nuisance` group, dims (flight, sizer): pooled lnD shift,
  concentration factor and their 1-sigma; plus campaign-level impactor
  values and Sigma_delta as variables with a `sizer` dimension.
- Comments state explicitly: pooling constrains within-flight CRI
  variation; the flight-mean CRI level is still set by the sizer
  calibration priors.
- Existing per-window `sizing_scale_shift`, `psd_scale_factor_fit`,
  `*_dry_fit` keep their meaning (posterior under the window's prior).

## 7. Validation gates (in order)

- **G1 Identity.** Pooling off, or Sigma_delta -> infinity, reproduces
  the V7 retrieval and uncertainty outputs to numerical precision.
- **G2 Synthetic recovery.** Forward-simulate flights with a constant
  theta_f per flight x sizer, Sigma_delta-sized deviations, and
  within-flight RRI variation; check recovery of theta_f, Sigma_delta and
  the within-flight RRI pattern, and 1-sigma coverage of ~68%.
- **G3 Degeneracy check.** Synthetic flight with a flight-mean RRI offset
  compensated by a theta_f offset along the degenerate direction: the
  pooled posterior along that direction must stay at prior width
  (no spurious collapse). Fails without Sect. 3.
- **G4 Held-out closure.** Withhold 20% of windows per flight; pooled
  theta must predict their dry closure better than theta = 0 and no
  worse than their own per-window fit.
- **G5 PI-Neph.** Within-flight RRI variability and correlation against
  co-windowed PI-Neph GRASP RRI (V1: r ~ 0.05). Expect improvement in
  within-flight correlation only; offsets are not expected to change.
  [review] Cannot pass in a sizing-corrected run (F1, F5); drop unless
  G0a shows a config with an RRI ceiling below 0.026.
- **G6 LAS vs UHSAS.** Run the SEAC4RS LAS-only and UHSAS variants:
  flight-level CRI agreement on flights with both sizers should improve
  ([review] RRI is already identical and prior-bound in both, F1; test
  IRI and the PSD shape check of G0d instead);
  the 2026-12-03 absorption-consistency gap on LAS windows (z = +0.32)
  should shrink or be explained.
- **G7 Cross-campaign.** Sigma_delta and theta_f distributions for every
  campaign; theta_f well outside N(0,1) flags a prior that is
  mis-specified for that sizer (feeds the empirical-prior todo).

## 8. Open questions (Reed)

- **Q1 Pool unit.** Flight x sizer is the default. Also split at inlet
  flag changes (LARGE normal vs HiCAS inlet), data gaps longer than N
  minutes, or same-day multi-leg flights?
- **Q2 Impactor terms.** Pool D50/steepness per campaign x variant, or
  leave them per window?
- **Q3 Sigma_delta scope.** Shared per campaign x sizer (proposed), or
  per flight when a flight has enough windows?
- **Q4 Reporting.** Products (`*_calculated`, wet/ambient states) are
  reported at theta = 0 (archived PSD), with the known shift counted as
  uncertainty. With a well-determined theta_f, keep that convention, or
  report at the pooled theta? (Reporting at theta_f is a data-derived
  PSD correction, not a fixed fudge factor, but it changes the meaning of
  `*_calculated`.)
- **Q5 Pressure term.** Include beta ln(p) from the start, or only after
  G7 shows it is generic? [review] The altitude trend is common to both
  sizers (F4), so it does not belong on a per-sizer lnD term; settle G0e
  first.
- **Q6 Kappa.** The ratio objective already cancels PSD amplitude errors;
  pass the pooled prior to the kappa stage anyway, or leave it?
- **Q7 Campaign level.** A third level (theta_f ~ N(theta_campaign,
  Sigma_between)) is possible, but the campaign-mean CRI is then
  degenerate with theta_campaign in the same way. Skip unless G7 shows
  strong campaign-wide offsets.

## 9. Effort estimate

- Prior generalization in the retrieval and uncertainty paths + identity
  test (G1): ~0.5 day.
- `nuisance_pooling.py` with the CRI-offset marginalization,
  hyperparameter estimation, leave-one-out: ~1 day.
- run.py loop, checkpointing, export, docs: ~0.5 day.
- Validation G2-G7 and write-up: ~2 days (SEAC4RS first, then all
  campaigns).

Total ~4 days.

[review] Not to be started before G0a-G0e. Routes 1-2 of Sect. 0 cover
the diagnostic and the amplitude-free products in under a day.
