# Spec: per-window PSD fit state ("fit, then model everything")

Written 2026-12-07 (Reed + Claude) for the agent implementing it.
Status: **APPROVED APPROACH, not implemented.** Replaces
`NUISANCE_POOLING_PLAN.md` as the thing to build; that file keeps the
review evidence (its Sect. 0, F1-F8).

Decided separately and assumed here, not specified here:

- The spectral shape of the IRI is fitted (information mostly from the
  absorption channels).
- The `*_calculated` variables are removed and the fit-state variables
  are relabelled "modeled". This spec says "modeled" for any product
  computed from the fit state and sets no variable names.

## 1. Goal

Good scattering and absorption at every output wavelength, dry, at the
humidified reference RH and at ambient RH.

Method: adjust the measured PSD along its known error modes until Mie
on that PSD agrees with the measured scattering and absorption, with a
realistic prior on the refractive index; then compute every product from
that one state (PSD, CRI, kappa). The PSD itself is not a product and is
not claimed to be correct; the optics computed from it are.

## 2. Why this design (evidence)

All numbers from `scripts/fit_state_checks.py` on the nine V6 files
(Sect. 7); details for SEAC4RS in `NUISANCE_POOLING_PLAN.md` Sect. 0.

**E1. The products do not need the PSD to be determined.** Once the
state reproduces the measured anchors (dry scattering channels, dry
absorption channels, humidified enhancement at the wet wavelength), the
remaining products depend only weakly on which error mode took the
blame. Per +1 prior sigma of the diameter shift, with kappa re-fit, the
largest change in any unmeasured product ratio (scattering or absorption
at an output wavelength relative to the nearest measured one, f(RH) at
90 and 95%, the wavelength dependence of f(RH), the absorption
enhancement) is 0.3-1.8% across the nine files. The concentration scale
changes none of them; RRI +0.03 changes them by at most 1.2%.

**E2. Scattering barely responds to RRI once the sizer RI remap is on**
(-2.6 to +4.5% for RRI 1.49 -> 1.55, against ~20% for Mie alone). RRI
stays prior-bound, and that does not matter for the optics. Kappa does
move with it (+5 to +8% per +0.03 RRI; +1 to +5% per sigma of diameter
shift), so kappa is an effective value conditional on the RI prior and
the PSD state. The same holds for the IRI.

**E3. Three scattering channels support two PSD-side numbers per
window: amplitude and spectral tilt.** That is what to fit. Which
physical mode produces them is not identifiable from the optics, and
PSD diversity within a flight does not identify it either: regressing
the closure on the per-window diameter-shift sensitivity gives shifts
from -16 to +17 sigma, unrelated to the amplitude-implied values, in
every campaign. So no pooling across windows is needed or justified for
identifiability.

**E4. The current priors cannot reach the corrections the data ask
for.** The median fitted scale (alongside the slope of R2) is 0.9-1.2
on ACTIVATE but 1.3-1.8 on SEAC4RS, DISCOVER-AQ and KORUS-AQ, against a
concentration prior of 10-20%; the UHSAS tilt on SEAC4RS needs a -3 sigma diameter shift. That
is why the V7 fit state still misses SEAC4RS UHSAS scattering by 7% at
450 nm and 3% at 700 nm.

## 3. Requirements

**R1. Fit two PSD-side parameters per window, from the dry scattering
channels:** a concentration scale (the existing mode, all bins) and one
tilt mode. Both get near-flat priors so the data decide: sd 2.0 on
ln(scale), sd 5.0 on the slope, to be confirmed in T3. (Corrected
2026-12-07 in the V8 spec review. The first values here, 0.5 and 1.0,
were too tight: under S_meas a slope prior of 1.0 halved the fitted
slope on SEAC4RS UHSAS and left 450 nm 4.7% low;
`scripts/v8_state_step_checks.py`.) These fit
priors are deliberately wider than the reference sigmas used for the
flags in R8: a prior tight enough to make "3 sigma" meaningful would
also stop the fit from reproducing the nephelometer spectrum, because
the per-channel calibration term in S_meas (about 8% on the 450/700
tilt) is as large as the tilt corrections being fitted.

**R2. Tilt mode: size-dependent counting efficiency of the optical
sizer**, dN/dlogDp x (D / D0)^s on the optical-sizer bins only. Choose
the pivot D0 to minimise the correlation between scale and s (0.2 um
was used in the checks; a pivot nearer the scattering-weighted diameter
should decorrelate better). Reason for preferring it to the diameter
shift as the fitted mode: conditioning. With scale + diameter shift the
fitted shift runs to +6 to +8 sigma and the scale to 0.2-2.5 on
ACTIVATE (the shift has almost no tilt leverage for a total-inlet PSD:
+0.8% per sigma on ACTIVATE 2020); with scale + slope, s stays within
-1.9 to +1.0 and the scale within 0.8-2.4 (p10-p90) in all nine files,
at a residual that is smaller or equal to within 0.001.

**R3. Every other PSD mode stays at its calibration prior and is not
fitted:** diameter shift, impactor D50, steepness and density. They are
carried as uncertainty (R7). Do not add fitted modes without a channel
to constrain them.

**R4. The CRI and the fit state must be mutually consistent.** The V7
arrangement (CRI found at the unadjusted PSD with a linear nuisance
marginalization, fit state found afterwards at that CRI) is not valid
for corrections of this size; it is one of the two candidate causes of
the 15-18% absorption over-prediction on SEAC4RS LAS windows
(todo_reed.txt, "CHECK at V7"; the other is the shape of the mode). Either alternate (fit state, then CRI and IRI spectrum
on the adjusted PSD with only the R3 modes marginalized, then refit) to
convergence, or solve jointly. At convergence the modeled dry scattering
and absorption must reproduce the measured channels within the residual
the degrees of freedom allow (Sect. 4).

**R5. Kappa is fitted on the same PSD state** as the dry products, so
that the modeled enhancement at the wet wavelength reproduces the
measured one. Every humidified and ambient product then comes from that
state and that kappa. E1 was computed this way.

**R6. One state, all products.** No product may mix the adjusted and
the archived PSD. The archived `dndlogdp` is never modified.

**R7. Uncertainty of a modeled product** = the JOINT Laplace covariance,
under the measurement covariance, of the fitted parameters and the
unfitted modes of R3 (each with its own prior; RRI likewise), contracted
with the product sensitivities to all of them. (Corrected 2026-12-07:
the first wording added the R3 modes separately at prior width, which
double counts because fitted and unfitted modes are anti-correlated; it
gives 25-58% on modeled Sc550 against 6.5-7.4% joint.) The V7 term that counted the known-but-uncorrected
shift as uncertainty goes away, because the correction is now applied.
Calibration errors do not average down: at a measured wavelength the
modeled sigma must come out close to the measurement sigma.

**R8. Export the correction itself.** With the calculated variables
gone, the fitted scale and slope are the only record of how far the
archived PSD was from closure. Export both with their sigmas, the
spectral residual, the degrees of freedom, and flag bits for: large
correction, prior-limited fit, exact fit (no degrees of freedom).

Large-correction flag (decided 2026-12-07): more than 3 sigma in
amplitude or in slope, against ONE pair of reference sigmas used for
every campaign and sizer, not the per-config priors (the SEAC4RS LAS
priors were widened after its bias was found, so a flag built on them
stays silent on the sizer known to be worst). Reference values (decided
by Reed, 2026-12-07): 0.25 on ln(amplitude), 0.4 on the slope. Both are the
prior-predictive spread of the existing PSD modes at their nominal
1 sigma in the submicron configs (amplitude 0.22-0.30; tilt-equivalent
slope 0.31-0.44). Amplitude here is the pivot-independent quantity:
modeled dry scattering of the fit state over that of the archived PSD
at the same CRI. 3 sigma is then a factor 2.1 in amplitude, or a factor
3.7 change in counts at 0.6 um relative to 0.2 um. Export the two
z-scores as well as the bit. Expected rates from Sect. 7: slope flag on
49% of SEAC4RS UHSAS windows (per-flight median 2.0 to 4.8 sigma,
highest on the last two UHSAS flights, where the sizer is known to have
drifted), 6% on DISCOVER-AQ 2014, at most 2% elsewhere; amplitude flag
on at most 2% anywhere. The flag marks disagreement between the sizer
and the nephelometer spectrum; it cannot say which is wrong.

**R9. Say what the modeled values are.** Variable comments and
`THEORY.md` must state that modeled scattering and absorption at
measured wavelengths agree with the measurements by construction and
are not a closure test; that the adjusted PSD is a fitting device; and
that kappa and IRI are effective values (E2).

## 4. Degrees of freedom

Fitted per window: scale, slope, IRI level, IRI spectral shape (4,
assuming one shape parameter; adjust the table if the IRI fit has
more), plus kappa from the wet channel. RRI is prior-bound.

| campaign | scattering | absorption | data | fitted | left |
|---|---|---|---|---|---|
| ACTIVATE, DISCOVER-AQ | 450/550/700 | 470/532/660 | 6 | 4 | 2 |
| SEAC4RS | 450/550/700 | 470/532 | 5 | 4 | 1 |
| KORUS-AQ | 550/700 | 532/660 | 4 | 4 | 0 |

With 0-2 degrees left, the reduced chi^2 gate of V7 no longer means
what it did. Redefine the acceptance gate on the residual that remains
(scattering curvature; the third absorption channel where there is one)
and on parameter plausibility (R8 flags), and state it in `THEORY.md`.
KORUS-AQ fits exactly and has no internal check at all.

## 5. Tests

T0-T2 before release of any campaign. T3, T4 and T5b on EVERY campaign
config, not only SEAC4RS; T5 and T6 where they apply. The approach was
developed on SEAC4RS and only smoke-tested elsewhere (Sect. 7).

- **T0 Identity.** Slope disabled and the scale prior at its V7 width
  reproduces the V7 fit state to numerical precision.
- **T1 Synthetic recovery.** Forward-simulate windows from real PSDs
  with a known scale and slope, draws of the R3 modes, and measurement
  noise. Judge the PRODUCTS, not the parameters: f(RH) at 90 and 95%,
  scattering and absorption at unmeasured wavelengths. 1-sigma coverage
  near 68%.
- **T2 Consistency (R4, R5).** Converged state reproduces measured
  scattering, absorption and wet enhancement; the result does not depend
  on the starting CRI.
- **T3 Cross-campaign parameters.** For every campaign: distributions
  of scale and slope per flight x sizer, fraction of windows per flag,
  residual, and the shift of IRI, SSA and kappa against V7 with the
  cause of each shift stated. Set the R1 prior widths from this.
- **T4 Spectral curvature (diagnostic, not a test of the correction).**
  Fit without one scattering channel and predict it, next to a plain
  Angstrom power law through the other two. With two fitted parameters
  and three channels this is the same single number as the fit residual:
  the curvature of the spectrum, which is the one scattering quantity
  the fit does not set. It says whether Mie on the adjusted PSD curves
  the spectrum better than no curvature at all. Smoke-test result
  (Sect. 7): Mie is about twice as good as the power law on SEAC4RS and
  DISCOVER-AQ 2013CA, and about twice as bad on ACTIVATE 2021, 2022 and
  DISCOVER-AQ 2013TX, where it predicts the held-out 550 nm channel 5-6%
  high in nearly every window. Report it per campaign, carry the
  curvature residual in the sigma of the interpolated wavelengths, and
  find the cause where Mie loses (channel calibration against PSD
  shape).
- **T5 Two sizers, one aerosol (tests the PSD correction).** SEAC4RS,
  and DISCOVER-AQ 2013CA and 2014, which archive both a UHSAS and a
  LAS. On windows retrievable with either spectrum, the modeled products
  from the two states (ambient scattering, absorption at unmeasured
  wavelengths, kappa, effective radius) must agree, and the two adjusted
  PSDs must be closer to each other than the archived ones over the
  sizes that carry the scattering (weight the comparison by each bin's
  contribution to Sc550).
- **T5b Independent sizers at the two ends (tests the PSD
  correction).** The scattering constrains the correction only where
  the scattering comes from (roughly 0.25-0.8 um); outside that range
  the power law is an extrapolation. Check it against instruments that
  are not in the fit: the APS above 0.56 um (SEAC4RS, DISCOVER-AQ
  2013CA, 2013TX and 2014) and the SMPS where it overlaps the optical
  sizer (0.1-0.25 um on SEAC4RS and DISCOVER-AQ; not ACTIVATE, whose
  SMPS stops at 0.09 um; KORUS-AQ to be checked). Does the adjusted PSD agree better or
  worse with each than the archived one? A fitted s of -1.2 with scale
  1.8 at 0.2 um raises the counts at 0.12 um threefold, which the SMPS
  overlap may well contradict. If it does, restrict the slope to bins
  above the overlap (hinge at D0) and repeat.
- **T6 Optics that see more than the PSD holds.** One of the eleven
  configs has an optical sizer that stops near 1 um under total-inlet
  scattering: DISCOVER-AQ 2013TX (UHSAS to 1.0 um; submicron scattering
  is archived on only 4 of its 10 flights, hence the total variant). The
  other UHSAS runs use submicron scattering, and the other total-inlet
  runs use a LAS reaching 3.2 um (ACTIVATE 2020) or 5.6 um (KORUS-AQ).
  Where 2013TX has both nephelometers, total / submicron scattering at
  550 nm is 0.98 (p10-p90 0.87-1.09; 3% of seconds above 1.15), so
  supermicron scattering is within the calibration difference between
  the two instruments, and its fitted scale (1.4) is no larger than in
  the submicron DISCOVER-AQ runs (1.4-1.7). Decided (Reed, 2026-12-07): do
  not add the APS to the retrieval PSD; 2013TX stays a total-inlet run. Use the APS, which 2013TX archives, to
  compute the supermicron share of scattering per window and flag
  windows above ~10% (APS coverage per flight not yet checked). A
  coarse-share flag is also worth having in the submicron variants,
  where the absorption channels are total-inlet while the PSD is
  impactor-weighted, so supermicron absorption (dust) folds into the
  fitted IRI; take it from the APS, or from the LAS above 1 um on
  ACTIVATE.

Not validation, do not report as such:

- Agreement of modeled and measured values at fitted channels (R9).
- CRDS dry extinction against modeled extinction. Modeled extinction is
  measured scattering + absorption by construction, so this compares
  optical instruments and says nothing about the PSD correction. It
  remains a useful instrument cross-check in the campaign notes.

## 6. Out of scope

- Flight-level pooling of the nuisances (`NUISANCE_POOLING_PLAN.md`).
  A per-flight summary of the R8 parameters is a cheap optional add-on.
- Retrieving RRI. Needs a different observable (backscatter fraction,
  SMPS-vs-optical overlap); see ISARA issue #19.
- Output wavelengths outside 450-700 nm and angular quantities. E1 was
  not tested there and the choice of tilt mode should matter more.

## 7. Smoke test on other campaigns (2026-12-07, V6 files, pre-implementation)

`python scripts/fit_state_checks.py FILE.nc [...]`, primary-sizer
windows, up to 16 flights per file. E1 = largest unmeasured product
ratio change per sigma of diameter shift. Fits are of the scattering
channels only; residual in ln units.

| file | sizer | windows | E1 | scale-only residual | scale+slope residual | slope s (p10..p90) | scale (p10..p90) |
|---|---|---|---|---|---|---|---|
| ACTIVATE 2020 total | LAS | 111 | 0.3% | 0.052 | 0.012 | -0.54..-0.02 | 0.98..1.56 |
| ACTIVATE 2021 submicron | LAS | 145 | 0.8% | 0.042 | 0.023 | -0.06..+0.96 | 0.78..1.18 |
| ACTIVATE 2022 submicron | LAS | 159 | 0.9% | 0.050 | 0.024 | -0.06..+1.00 | 0.76..1.26 |
| DISCOVER-AQ 2013CA submicron | UHSAS | 15 | 0.8% | 0.011 | 0.005 | -0.34..+0.16 | 1.50..1.81 |
| DISCOVER-AQ 2013TX total | UHSAS | 106 | 0.8% | 0.034 | 0.030 | -0.62..+0.56 | 1.04..1.82 |
| DISCOVER-AQ 2014 submicron | UHSAS | 18 | 0.9% | 0.033 | 0.015 | -0.88..+0.97 | 0.85..2.10 |
| KORUS-AQ 2016 total | LAS | 33 | 1.3% | 0.028 | exact | -0.68..-0.18 | 1.28..2.02 |
| SEAC4RS UHSAS | UHSAS | 108 | 1.0% | 0.055 | 0.007 | -1.88..-0.57 | 1.21..2.38 |
| SEAC4RS LAS | LAS | 187 | 1.8% | 0.022 | 0.006 | -0.02..+0.85 | 1.07..1.73 |

Curvature check (T4) and flag rates (R8), same windows. Held-out 550 nm:
median |error| of the prediction from 450 and 700 nm.

| file | Mie scale+slope | Angstrom power law | slope beyond 3 sigma (0.4) | amplitude beyond factor 2 |
|---|---|---|---|---|
| ACTIVATE 2020 total | 2.5% | 2.5% | 1% | 0% |
| ACTIVATE 2021 submicron | 4.8% | 2.2% | 1% | 0% |
| ACTIVATE 2022 submicron | 5.0% | 2.3% | 2% | 0% |
| DISCOVER-AQ 2013CA submicron | 1.2% | 2.9% | 0% | 0% |
| DISCOVER-AQ 2013TX total | 6.3% | 2.1% | 1% | 0% |
| DISCOVER-AQ 2014 submicron | 3.2% | 4.5% | 6% | 0% |
| KORUS-AQ 2016 total | n/a (2 channels) | n/a | 0% | 0% |
| SEAC4RS UHSAS | 1.5% | 3.3% | 49% | 0% |
| SEAC4RS LAS | 1.3% | 3.4% | 2% | 2% |

Read with care: DISCOVER-AQ 2013CA and 2014 have only 2 and 4 flights
with 40 or more primary-sizer windows; ASIA-AQ 2024 and DISCOVER-AQ 2011
have no V6 output and are untested; the fits here are scale + slope on
scattering alone, without the IRI spectral fit, the CRI alternation or
any prior. ACTIVATE 2021 and 2022 keep a 2% residual after the
two-parameter fit, which the gate of Sect. 4 has to accommodate.

## 8. Decisions and open choices

Decided 2026-12-07 (Reed):

- Large-correction flag at 3 sigma, reference sigmas 0.25 on
  ln(amplitude) and 0.4 on the slope, the same for every campaign and
  sizer (R8).
- T4 is a curvature diagnostic, not a test of the correction; T5 and
  T5b are the tests of the correction.
- The APS is not a retrieval input. It supplies the coarse-share flag
  and the large-end check of T5b. DISCOVER-AQ 2013TX stays total-inlet
  (T6).

Nothing is open. Decided by Reed 2026-12-07: windows carrying the
large-correction flag are released with their products; users filter on
the flag or the z-scores.

Closed 2026-12-07 (see `V8_CHANGES_SPEC.md` Sect. 11): prior widths for
scale and slope (2.0 and 5.0); the slope is hinged, acting only on
optical-sizer bins above D0 = 0.2 um, which fits the same as the plain
power law of R2 on all nine files (`scripts/fit_state_checks.py`, D6).
