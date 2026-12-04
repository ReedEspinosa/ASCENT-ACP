# Plan: flight-level pooling of the PSD nuisance amplitudes (theta)

Drafted 2026-12-03 (Reed + Claude). Status: **DRAFT FOR REVIEW, not
implemented.** Target: V8, after V7 (sizer flag, nonlinear fit state,
`channel_measured`) ships. Decided in discussion: pool per flight x
optical sizer; do NOT use a short-timescale (Kalman/RTS) smoother.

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
- **G6 LAS vs UHSAS.** Run the SEAC4RS LAS-only and UHSAS variants:
  flight-level CRI agreement on flights with both sizers should improve;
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
  G7 shows it is generic?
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
