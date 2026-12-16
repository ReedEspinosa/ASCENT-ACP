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
| Ready? | runs today; kappa not trustworthy | V10 produced 2026-12-18 | needs an extinction-based path and a choice for absorption |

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
- **Against the archived ISARA product (R4):** kappa 0.069 here, 0.102 there
  (r 0.54); imaginary index 0.0085 and 0.0039 (r 0.49). Not yet explained.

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

**KORUS-AQ has the opposite problem.** Its "total" nephelometer sees 0.33
[0.14, 0.49] of the scattering the LAS reports above 1 um (ACTIVATE 2020, same
test: 0.84 [0.75, 0.92]). The APS reports as much as the LAS or more, and angular
truncation does not explain it. The value is soft: most coarse-rich windows
come from four flights (05-03, 05-04, 05-06, 05-30), and it moves by 0.14 for a
5% change of the fine part. In V10 the coarse share exceeds 0.2 in 796 of 5365
windows (15%), 551 of them on those flights. There the fit pulls the PSD down:
amplitude 0.90 at a share of 0.2-0.3 and 0.73 above, against 1.29 below 0.1.
With an effective cut of 2.5 um the amplitude is 1.17 and the imaginary index
6% higher (stated uncertainty about 40%); scattering and kappa do not change
(80 windows). The cut is not pinned down (closure 2.5 um, 550-700 nm slope 1.2
um), so V10 stays as it is; asked of LARGE.
