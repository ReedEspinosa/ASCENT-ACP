# Scouting three more campaigns: ASIA-AQ, PACE-PAX, AEROMMA (2026-12-16)

Availability, fit to the pipeline and first intake results. PACE-PAX became a
product on 2026-12-18 (V10); the other two are not. Scripts and full outputs: `processing_logs/new_campaigns_20261216/`
(local, not in git). Checks and terms: `CAMPAIGN_INTAKE.md`.

| | ASIA-AQ 2024, DC-8 | PACE-PAX 2024, CIRPAS Twin Otter | AEROMMA 2023, DC-8 |
|---|---|---|---|
| Data | on disk, merged (V2), 16 science flights | downloaded (0.8 GB), merged (V2), 17 flights | one flight with aerosol data in the public NCEI archive; the rest only at NOAA CSL, behind a data-policy form |
| Scattering | 450/550/700 nm, submicron and total | 450/550/700 nm, total only, at RH_Sc (median 38%, 29% of the time > 45%) | none; 405/532/664 nm extinction (PM2.5) |
| Absorption | PSAP 470/532/660 | TAP filter photometer 465/520/640 | photoacoustic only |
| Hygroscopicity | gamma 550 nm | gamma 550 nm, present 42% of the time | extinction at ~79% and ~84% RH, 664 nm |
| Sizes | SMPS 3-94 nm, UHSAS 59-1054 nm, APS | UHSAS, APS; no mobility sizer | merged NMASS + UHSAS 3-1070 nm |
| Windows passing QC | 5244 | 1655 | not merged |
| Ready? | V10 produced 2026-12-17, without kappa | V10 produced 2026-12-18 | needs an extinction-based path and a choice for absorption |

## ASIA-AQ

Config `configs/asiaaq_2024_full.json`. The draft config used DISCOVER-AQ bin
tables (the SMPS one spans 10-282 nm, the instrument 3-94 nm); the tables now
come from the headers (`ASIAAQ_*_bins.csv`, identical on all 16 flights).
Basis: everything STP, LARGE's factor equals ours (median 1.0000).
A first retrieval (test folder): 5042 of 5244 windows pass, no errors.
Follow-up 2026-12-17 (`processing_logs/asiaaq_deepdive_20261217/`):

1. **Gamma is far too low (confirmed).** At an inorganic mass fraction of
   0.5-0.6 the median gamma is 0.06, against 0.34 on SEAC4RS and 0.48 on
   KORUS-AQ; the slope on that fraction is 0.19 against 0.52-0.63. Two CCN
   counters on the measured size distribution give a kappa of 0.5-0.7
   (probably high, since the sizers read low), where gamma gives 0.03. The
   cause cannot be found from the files, which hold neither nephelometer RH.
   Dry products do not use gamma. No kappa or ambient product until LARGE
   has looked at it.
   **Decision 2026-12-17 (Reed): the ASIA-AQ product is dry only.** Other
   sources of kappa in the files: the CCN counters (0.5-0.7, but at a critical
   diameter of about 50 nm and at supersaturation) and AMS composition by
   volume mixing (median 0.36, nearly every window, the right size range).
   The AMS route is an option and is not used: composition stays an
   independent check on the retrieval (closure). Untested: how well it
   predicts the measured kappa on KORUS-AQ and SEAC4RS. No DASH-SP and no
   humidified extinction on board. The files hold no nephelometer RH, so
   gamma cannot be recomputed.
2. **The total nephelometer reads about 15% low at 700 nm (confirmed).**
   Submicron/total is 1.03 at 450 and 550 nm and 1.21 at 700; submicron
   cannot exceed total, and the total instrument's spectral curvature is the
   one unlike the other campaigns. Not uniform: 20 of 26 flight dates above
   1.14, one at 0.91. The config uses the submicron instrument.
3. **The UHSAS reads low above 0.2 um (likely).** Retrieved amplitude 1.56,
   flights 1.35-1.90. An independent mobility sizer agrees with it within 12%
   at 0.10-0.18 um and gives 1.4-1.5 times its number at 0.20-0.25 um (540
   scans before 12 March; that sizer fades afterwards). Undersizing by 5-10%
   would do. AMS + BC volume over UHSAS volume is 0.93, inside its uncertainty.
4. **No evidence against the 1 um cyclone.** The first hint of 2.25 um came
   from the submicron/total ratio and goes away once the angular truncation
   of the total nephelometer is modeled.

Some Korean instruments on board require the PI's approval before use; they are
not merged.

**AEROMMA, correction 2026-12-17 (Reed):** the NOAA LiNeph was probably on
board, so "no nephelometer" in the table above may be wrong. Not checked;
the data are in NOAA's archive behind its data-policy form and have not been
processed.

## PACE-PAX

Config `configs/pacepax_2024_full.json`. 0 of 12 pre-retrieval checks flagged;
basis STP, confirmed by counting noise (slope -0.02).

1. **The nephelometer agrees with the LiNeph as far as water allows.**
   LARGE / NOAA LiNeph (dried, PM2.5, 405 and 660 nm): 1.12 and 1.09 at
   30-35% RH, 1.27 and 1.32 above 50%; near 1.0 below 30% RH, but on 8
   minutes only. It is not the source of a 1.3-1.4 closure gap.
2. **The UHSAS reads low by about 1.3-1.4** where fine particles dominate. Its
   last bin (0.95-1.05 um) reads a quarter of the one below and is not used.
3. **Coarse particles matter:** only total scattering was measured, and the
   APS supplies a median 12%, up to a quarter, of the modeled scattering. The
   retrieval PSD now takes the APS above 0.95 um (next section). LARGE advises
   UHSAS + APS, not POPS.
4. No mobility sizer: `psd.smps_bins_csv = ""` is now allowed.
5. Cloud mask: the PVM liquid water has offsets up to 0.005 g/m3, so its
   threshold is 0.01 here; CIP number > 1 /cm3 as elsewhere. No PVM on two
   flights (08-29, 09-03).
6. The archive holds an ISARA product of another group (R4, 30 s), a useful
   comparison.
7. The LiNeph files have phase functions at 405 and 660 nm in arbitrary units
   and no polarization.

### The APS section of the retrieval PSD (2026-12-17)

`psd.aero_*` in `config.py`; off for every other campaign, whose fits are
unchanged to the last digit (28 V10 windows refitted).

- **Diameter.** The APS gives the aerodynamic diameter of unit-density spheres.
  The volume-equivalent one is D = D_a / sqrt(rho_p/chi), with particle density
  over dynamic shape factor as one number: 2.0 for dry sea salt, 1.9 for
  mineral dust, 1.55 for salt holding water at 50% RH. Used: 1.8 with a 15%
  uncertainty. Where UHSAS and APS overlap (0.65-1.05 um) the density that
  matches them has a median of 1.6, and 1.8 leaves 3% between them. Slip and
  the APS's own density effect at high speed are neglected; the optics treat
  all particles as spheres.
- **Correction.** The fitted PSD correction belongs to the optical sizer and is
  not carried onto the APS bins. They keep their archived number, with a 20%
  uncertainty; number and density uncertainty enter the products' error bars.
- **Missing data.** A window without any APS data is not retrieved.
- **Result (1891 windows, test folder).** Without the APS the correction
  amplitude climbs with the coarse share from 1.51 to 2.28; with it, it stays
  at 1.36-1.48, and chi2 falls from 0.60 to 0.29 in the coarsest class. The
  imaginary index drops by 9% (little coarse) to 35% (most). Kappa is
  unchanged.
- **Sensitivity.** Densities of 1.55 and 2.1 move the imaginary index by -5 and
  +4% (median; -9 and +8% where the coarse share exceeds 0.2), against a
  stated uncertainty of 31%.
- **Against the archived ISARA product (R4):** explained 2026-12-16 by the
  differences between the stock algorithm and this one; see "The archived
  ISARA product" below.

### The archived ISARA product (2026-12-16)

R4 (30 s, stock algorithm) holds its own inputs, so it can be rebuilt. The stock
rules applied to them give its kappa with r 0.99 and the same median
(0.100/0.098), its imaginary index with r 0.86 (0.0060/0.0062), and its modeled
scattering within 1%.

| kappa (1067 samples) | median |
|---|---|
| stock: modeled wet scattering must equal the measured, RH 0 to 80% | 0.100 |
| fit the wet/dry ratio instead | 0.072 |
| ... and start the growth at the RH of the measurement, not at 0% | 0.058 |
| ... and our size distribution and index | 0.057 |
| V10, matched minutes | 0.067 |

| imaginary index (1357 samples) | median |
|---|---|
| stock | 0.0060 |
| our estimator, no 20% / 1 Mm-1 acceptance gates | 0.0060 |
| ... and the amplitude of the optical sizer fitted | 0.0060 |
| ... and an APS density of 1.8 instead of 1.0 | 0.0079 |
| ... and scattering as sampled instead of at 0% RH | 0.0075 |
| V10, matched minutes | 0.0082 |

- **Kappa:** the stock fit matches absolute wet scattering, so where the sizers
  read low (modeled over measured dry scattering 0.93 in the median) kappa makes
  up for it. It also takes gamma's extrapolation to 0% RH as measured growth.
- **Index:** R4 uses aerodynamic APS diameters as geometric ones. Its `dry_rho`
  is 1.0 in all 7674 samples. The published density routine starts at the 78th
  bin of the optical sizer; with the 25 archived UHSAS bins nothing is left and
  it returns its default of 1.0. Coarse particles are then too large, carry 29%
  of the modeled scattering instead of 16%, and need less absorption. That R4
  ran this version of the routine is inferred from the constant value.
- **Correction:** the 0.0039 first quoted here for R4 was wrong. The file holds
  0, not a missing value, in `dry_IRI` where nothing was retrieved, and those
  zeros were averaged in. The median is 0.0062.
- Its metadata give 20% as the dry RH; the stored values are at 0%.
- Not explained: minute-to-minute scatter (r 0.46 for kappa and 0.66 for the
  index against V10; 0.65 and 0.77 with our rules on their inputs).

### V10 product (2026-12-18)

`ISARA_PACEPAX_2024_total_60s_V10.nc`: 2123 of 2128 windows retrieved on 14
days, 1560 with kappa, 1447 with ambient products. Closure at 450/550/700 nm
0.98/1.01/1.00, amplitude 1.45, imaginary index
0.008, kappa 0.074 (3% negative).

The sizers sample at the nephelometer's RH, so the scattering is used as sampled
and not adjusted to 40% RH. The test runs above still adjusted it; the change
adds 293 windows (humid seconds without gamma were lost) and raises the
amplitude above 50% RH from 1.26 to 1.34. A first run of the same day
held 58 windows of interpolated data between the two flights of 09-06; the merge
engine was fixed and the file remade. The index of the "dry" state can
therefore include water, and for wet sea salt it would lie below the 1.47 the
real index is confined to.

## AEROMMA

1. **No nephelometer and no filter absorption.** Scattering would be extinction
   minus photoacoustic absorption.
2. **Photoacoustic noise** on the one flight looked at (2023-08-26, 60 s, where
   extinction > 10 Mm-1): at 532 nm 53% of windows are zero or negative (median
   SSA 1.00), at 664 nm 25%; only 405 nm is stable (SSA 0.95, r 0.97 with BC).
3. **Access.** The full set is at NOAA CSL behind a form accepting a policy
   (tell the PIs of planned publications, offer co-authorship where the data
   are essential). The size distributions of that flight are still marked
   preliminary. The LiNeph flew, but the NCEI snapshot of the final data
   (10 February 2025) holds no LiNeph file; whether the CSL site has one cannot
   be seen without accepting the form.

## Scattering above the largest size bin, all campaigns (2026-12-17)

`processing_logs/coarse_coverage_20261217/`. Share of the measured 550 nm
scattering above the last bin used, median (90th percentile).

| file | nephelometer | last bin, um | missing | basis |
|---|---|---|---|---|
| SEAC4RS (both) | 1 um cut | 0.94, 1.12 | 0.0% (0.1%); up to 1% (4%) if the cut were 2.25 um | APS |
| DISCOVER-AQ 2013CA, 2014 | 1 um cut | 1.12 | 0.0%; 0.2% (2%) at 2.25 um | APS |
| DISCOVER-AQ 2013TX | total | 1.12 | 0.0% (0.1%) | APS |
| ACTIVATE 2021, 2022 | effective 3.25 um | 3.55 | 0.0% | cut |
| FIREX-AQ | effective 2.25 um | 2.60 | 0.0% | cut |
| KORUS-AQ | total | 4.47 | 0.3% (2%) | LAS spectrum carried on flat to 5 um |
| ACTIVATE 2020 | total | 3.55 | at most 9% (22%), before inlet losses | as KORUS-AQ; closure shows no sign of it (slope -0.22 [-0.49, -0.01], +1 expected) |

So no V10 file lacks significant scattering for want of larger bins; ACTIVATE
2020 is the only one without a direct measurement of it.

**KORUS-AQ has the opposite problem: its "total" nephelometer misses most of the
coarse particles (2026-12-16).** The header gives no size cut. Evidence, none of
it from LARGE:

- **The coarse mode is real.** In 35 layers where the LAS is coarse-dominated at
  1020 nm, the 4STAR optical depth across the layer (no inlet involved) needs a
  median 3-4 times the coarse extinction the LAS reports, and at least as much
  in 83% of them. Filter calcium follows the LAS coarse volume (rank
  correlation 0.83, 971 filters) and is a plausible 9% of its mass. The APS
  agrees with the LAS. So the LAS does not overcount; large particles are lost
  before it too.
- **The nephelometer sees a third to a half of it** (0.2-0.5 is the range to
  defend). A complete nephelometer would give about 0.76, not 1, after the
  standard truncation correction; the same test gives 0.84 in ACTIVATE 2020.
  Calcium cannot test this: the nephelometer residual per Ca is 0.33 of the
  LAS's, but [-0.07, 1.48] over flights.
- **The loss looks like a size cut, the same everywhere.** Sizers and
  nephelometer agree at 550 and 700 nm with a cut at 2.0-2.25 um geometric
  (flight bootstrap 2.0-2.5), about 2.7-3.0 um aerodynamic at density 1.77. It
  is 1.75-2.5 um on 11 of 12 flights with enough coarse windows (3.0 on 05-12),
  2.0-2.25 for every class of coarse share, 1.75-2.25 for every altitude. A
  loss of 60% at all coarse sizes fits equally well, so the shape of the cut is
  open. The cut is an effective one that also takes up the truncation error; a
  hardware cut would be larger.
- **Likely hardware cause, not confirmed.** The headers of FIREX-AQ name the
  cyclone in front of the nephelometers: BGI SCC 2.654 at 22 L/min, a 1 um cut.
  The maker's chart gives 1.0 um at 21.8 L/min, 2.5 at 10, 4.0 at 6.6. Our
  effective cuts (FIREX-AQ 2.25, ACTIVATE 2021 and 2022 3.25, KORUS-AQ 2.7) are
  what it does at about 11, 8 and 9 L/min, as when one flow is shared by two
  nephelometers. The KORUS-AQ header mentions no cyclone.
- **Earlier numbers.** The 0.33 of the coarse scattering quoted on 2026-12-17
  stands (now 0.4 with both wavelengths); the 1.2 um cut from the 550-700 nm
  slope does not.

In V10 the coarse share exceeds 0.2 in 796 of 5365 windows (15%), 551 of them on
05-03, 05-04, 05-06 and 05-30. There the fit pulls the PSD down: amplitude 0.90
at a share of 0.2-0.3 and 0.73 above, against 1.29 below 0.1.

**Full retrievals with a cut (2026-12-17, test folders).** D50 in um aerodynamic:

| | V10 | 3.25 | 2.7 | 2.25 | 1.75 | 1.5 |
|---|---|---|---|---|---|---|
| windows retrieved of 5606 | 5365 | 5508 | 5538 | 5579 | 5582 | 5593 |
| d ln(amplitude) / d share, within flights | -0.78 | -0.35 | -0.09 | 0.20 | 0.45 | 0.56 |
| amplitude, coarse-rich / coarse-poor | 0.65 | 0.77 | 0.83 | 0.90 | 0.98 | 1.02 |

The amplitude is independent of the coarse share for 2.55 um (95% over flights
1.9-3.1). Misfit falls all the way to 1.5 um and cannot choose. Kappa, SSA and
ambient scattering do not change; the imaginary index rises 1-4% (median) and
moves by under 0.35 of its uncertainty between 2.25 and 3.25 um in 90% of
windows. Released as V10.1 on 2026-12-17 with 2.5 um, variant `PM2p5`.

**Could the aircraft inlet be the cause? (2026-12-17)** Not if the sizers and the
nephelometers share it, as they normally do; the headers do not say. An inlet
loss is common to both, and the gap is between them.

- The nephelometer's share of the LAS coarse scattering is 0.24-0.38 in every
  altitude band from 0 to 8 km (1403 dust-rich dry windows), without a trend.
- In ACTIVATE 2020 (another aircraft) the same test gives 0.84.
- So the loss is after the split: cyclone, flow split, tubing or the drier in the
  nephelometer line. Which one is open.
- The inlet does limit what all cabin instruments see. Against the CPSPD wing
  probe, relative to 2 um, the LAS falls to 0.3 at 3.2 um and 0.06 at 4 um; the
  APS falls more slowly. Shape only: the absolute level of the CPSPD is not
  usable, and LAS sizing contributes.

Against 4STAR at 550 nm the nephelometer + PSAP extinction is low in the dust
layers (4STAR 1.75 times it, 1.22 in layers with little coarse), but most of that
contrast comes from the conversion to ambient RH: against dry scattering the
ratios are 2.01 and 1.84. Do not quote it as the size of the coarse loss.
