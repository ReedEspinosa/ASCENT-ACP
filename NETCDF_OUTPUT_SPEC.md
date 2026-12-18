# ASCENT-ACP netCDF Output v2–v10 + Single-Pass Driver — Design Spec

Status: **implemented; v9 files produced 2026-12-12, v10 files 2026-12-15,
PACE-PAX v10 2026-12-18.**

## File versions

- **The whole number is the method.** Files with the same one share the
  algorithm, its conventions and the file layout, and can be used together. It
  goes up for all campaigns at once, when a change moves results everywhere.
- **The decimal is one file's revision.** When a campaign's file is replaced
  within a version (corrected inputs, a new group such as POLARA, a changed
  setting for that campaign), only that file becomes V10.1, V10.2 and so on;
  the others keep their number. The config's `output.version` carries it and
  the old file is kept.
- A campaign that joins later starts at the current whole number, as FIREX-AQ
  and PACE-PAX did with V10. Code that leaves the existing campaigns unchanged
  needs no new number.
- Every revision is listed here with what changed and why.

| file | version | date | change |
|---|---|---|---|
| nine files of V9, FIREX-AQ 2019 | V10 | 2026-12-15 | below |
| PACE-PAX 2024 | V10 | 2026-12-18 | new campaign |
| KORUS-AQ 2016 | V10.1 | 2026-12-17 | effective nephelometer cut of 2.5 um; file name changes from `total` to `PM2p5` (below) |
| ACTIVATE 2020, 2022 | V10.1 | 2026-12-17 | re-merged: no interpolated windows, 79 flights in 2022 (below) |
| FIREX-AQ 2019 | V10.1 | 2026-12-17 | POLARA group added, from the NOAA LiNeph (below) |
| ASIA-AQ 2024 | V10 | 2026-12-17 | new campaign, without kappa (below) |
| all twelve files | V10.2 | 2026-12-17 | `dndlogdp_modeled`; POLARA on the time grid (below) |

V10.2 is the set that is distributed. It was given to all twelve files at once,
whatever their number before, so that the set carries one version; no V10 file
that has a V10.1 was distributed. The earlier files are kept on disk.

A note per campaign (how a retrieval is made, limitations, known issues,
departures from the normal procedure) goes with the files:
`release_notes/ISARA_V10p2_campaign_notes.pdf`.

Known faults of the V10 files made 2026-12-15, fixed in the code 2026-12-18:

1. `coarse_scattering_fraction` is missing, instead of small, where the coarse
   sizer counted nothing in the bins that matter: 4520 of 5365 retrieved windows
   in KORUS-AQ, 1490 of 2786 in DISCOVER-AQ 2013TX, under 10% elsewhere. A
   diagnostic only; no retrieved value depends on it.
2. ACTIVATE 2022 stores four flights (2022-01-11 and 01-12, L1 and L2) as two
   rows each, the first and second half of the flight: two revisions of their
   SUMMARY files are on disk and each gave an envelope. No data are lost or
   repeated. V7-V9 have it too.
3. Two windows in ACTIVATE 2020 (02-28) and ten in ACTIVATE 2022 (two each on
   01-18, 01-24, 01-26; one each on 02-15, 02-16, 03-13, 03-29) hold
   interpolated optics. The merge engine drew straight lines between the two
   flights of a day when less than 72 min lay between them; the export drops
   those seconds except next to take-off and landing. It now fills at most 10 s,
   or one missed sample of a slow instrument. No other V10 file has such
   windows.

### v10.2: modeled size distribution; POLARA on the time grid (2026-12-17)

Export only: every file is made again from the bundle of its V10 or V10.1
retrieval. No variable that existed outside the POLARA groups changes
(`processing_logs/v10p2_20261217/`, local).

**`dndlogdp_modeled` and `dp_modeled`** in `/windowed/retrievals/isara`, on
`(flight, time, dp_mid)`: the size distribution of the window's fit state,
until now called a fitting device and not written.

- It is the archived `dndlogdp` with the optical-sizer bins remapped to the
  retrieved refractive index, times C, times R on optical bins and
  exp(s x + c x^2) on those above 0.2 um. The remap moves the diameters, so the
  values belong to `dp_modeled` (per window), not to `dp_mid`.
- The nephelometer cut is not applied: the `_modeled` optics are Mie on
  `dndlogdp_modeled` x `impactor_penetration` at `dp_modeled`. Recomputed that
  way from the files, scattering and absorption equal the stored values to
  5e-6 or better (60 windows in each of the twelve files).
- Built at export by `fit_state.modeled_psd` with the functions of the fit
  (`_base`, `psd_state`) from the stored parameters; no refit.
- Why now: users are told to rely on the fit state, and could not rebuild it
  (the remap is not in the file). Best constrained at 0.2-0.6 um; an
  extrapolation above about 1 um; archived x C below 0.2 um. The comment of the
  variable says so.

**POLARA on `(flight, time)`** (SEAC4RS, FIREX-AQ). The groups
`/windowed/retrievals/polara` and `/windowed_uncertainty/retrievals/polara`
lose their `cycle` axis.

- A record's values are repeated over the seconds it covers, start inclusive
  and end exclusive, and are fill elsewhere, as ISARA's window values are.
  Records never overlap in either campaign; 2186 (SEAC4RS) and 290 (FIREX-AQ)
  start at the instant the one before ends.
- `record_index` (in both groups) numbers the records; `time_start`,
  `time_end`, `time_mid` stay. `n_records`, `n_records_on_a_flight`,
  `n_records_on_the_grid` replace the `n_cycles*` attributes. A record outside
  every flight is not in the file (none in either campaign).
- Gone, because the grid gives them: `cycle`, `flight_number`, `window_index`,
  `latitude`, `longitude`, `altitude`.
- Text variables become numbers: the file date an integer (YYYYMMDD), the
  others (`level_source`, `kappa_source`, `bc_source`, `calibration_group`)
  categories with `flag_values` and `flag_meanings`.
- Every other record variable is on the grid with the value it had (147
  variables in FIREX-AQ, 119 in SEAC4RS, checked second by second).
- Size with both changes: +10 MB (SEAC4RS), +14 MB (FIREX-AQ); the ten files
  without POLARA change by -6 to +9 MB.
- `scripts/nc_windows.py` (`load_polara`) reads both layouts and returns one
  row per record as before.

### v10: ASIA-AQ, files without kappa (2026-12-17)

`ISARA_ASIAAQ_2024_submicron_60s_V10.nc` (DC-8; merged frame V3, made with the
merge engine that no longer fills long gaps). 5042 of 5244 windows retrieved on
16 flights; amplitude 1.56, imaginary index 0.021 (measured SSA 0.88 at 550 nm).

- **No kappa and no humidified or ambient products** (decision of 2026-12-17).
  LARGE's gamma is 5-8 times too low for the composition and the archive holds
  no nephelometer RH (`CAMPAIGN_SCOUTING_2026-12.md`). A kappa from AMS
  composition would be possible and is not used: composition stays an
  independent check on the retrieval.
- **New setting `isara.retrieve_kappa`** (default true) with `isara.kappa_note`.
  When false, gamma is used nowhere: the wet and ambient scattering targets are
  missing, so kappa is not attempted (`attempt_flag_kappa` = 0), and the dry
  scattering is taken as sampled, not adjusted to `filters.dry_ref_rh`.
- **In the file:** root attributes `kappa_retrieved` ("no") and `kappa_note`;
  the root comment and the comment of `kappa` say so; `kappa` holds fill; the
  `_wet` and `_ambient` variables are absent. `gamma550` stays under
  `/observations` as archived. Files with kappa gain `kappa_retrieved` = "yes"
  when next exported; nothing else changes for them.
- A bundle is exported only under the `retrieve_kappa` it was retrieved with.
- Made with commit df08560 (the file's `ascent_acp_git_sha`).
- The dry products equal those of the test retrieval of 2026-12-16, which used
  gamma and the frame V2, in 5031 of 5042 windows.

### v10.1: FIREX-AQ (2026-12-17)

`ISARA_FIREXAQ_2019_PM2_60s_V10.1.nc` adds `/windowed/retrievals/polara` and
`/windowed_uncertainty/retrievals/polara`. All 437 variables of V10 are
unchanged (the bundle is the same); the V10 file is kept.

- **Source:** POLARA 0.5.0 (commit 6623ed5) on the NOAA LiNeph, record file
  `POLARA_FIREXAQ_2019_records_v10.nc` next to the product
  (`polara.instrument = "LiNeph"`). 1302 records of about 10 s on 10 flights, in
  424 windows (median 2 per window); smoke above 50 Mm-1 only. Nothing is
  averaged onto the windows.
- **Not independent of ISARA in level and absorption.** Both use the LARGE
  nephelometer and PSAP. POLARA adds the angular shape at 405 and 660 nm; it
  uses no sizer.
- **Size.** Its fine effective radius is 15% below, and its fine volume at
  equal scattering 37% above, the LARGE sizers, with the same sign on all 8
  flights that can be compared. A difference between two measurements, not a
  known error of either; the cause is open.
- **Structural uncertainty.** `<name>_structural` in the uncertainty group
  (median 10% of the fine effective radius, 19% of the fine volume) is common
  to a flight and must not be reduced when records are averaged. It is fill for
  scattering and SSA, where no test was possible.
- **Kappa.** From the NOAA AOP extinction at 664 nm, not from the LARGE f(RH).
  In 191 matched windows the medians are 0.04 (POLARA) and -0.03 (ISARA), rank
  correlation -0.26. They are different measurements and disagree.
- **Timing.** `clock_lag_flag` = 1 in 478 records (flights of 08-02, 08-03,
  08-07 and 08-15): the LiNeph clock offset is uncertain there.
- **Reference state.** Extensive values were retrieved at 273.15 K and
  1013.25 hPa (`polara.T_ref_K`, `polara.P_ref_hPa`) and are converted to
  ambient like the rest of the file. SEAC4RS (PI-Neph, 1000 hPa) is unchanged:
  a re-export with this code gives all 440 variables of its V10 file.

### v10.1: ACTIVATE 2020 and 2022 (2026-12-17)

`ISARA_ACTIVATE_2020_total_60s_V10.1.nc`, `ISARA_ACTIVATE_2022_PM3_60s_V10.1.nc`.
Same method, settings and variables; new merged frames (2020 V4, 2022 V3)
correct faults 2 and 3, and the new files carry the fix of fault 1. ACTIVATE
2021 does not have faults 2 and 3 and stays at V10.

| | windows retrieved in the file, V10 | V10.1 | in both | of these unchanged |
|---|---|---|---|---|
| 2020 | 1957 | 1956 | 1955 | 1948 |
| 2022 | 6241 | 6234 | 6228 | 6078 |

- All archived scattering samples are in the new frames (391135 and 890128).
- Flights: 44 in 2020, 79 in 2022 (V10: 83 rows).
- Clock lags are found again from the new frames. The AMS lag moves by 1-4 s on
  19 days. On 2022-02-05 the optical data are now shifted by -5 s (V10: 0); the
  correlation peak is flat (0.36 either way), so the lag of that day is poorly
  known. It accounts for 107 of the 150 changed windows in 2022: scattering 1%,
  imaginary index 5%, kappa 2% (median change).

### v10.1: KORUS-AQ (2026-12-17)

`ISARA_KORUSAQ_2016_PM2p5_60s_V10.1.nc` replaces `ISARA_KORUSAQ_2016_total_60s_V10.nc`
(kept). Same code, inputs and variables; one setting changes,
`psd.impactor_d50_aero_um` from none to 2.5 (`CAMPAIGN_SCOUTING_2026-12.md`).

- Retrieved properties and modeled optics refer to the aerosol behind that cut,
  not to the total aerosol. The reported size distribution is not cut.
- The cut is inferred from closure, not documented by the data provider.
- 5573 windows retrieved (V10: 5365; 30 of those are lost), 5397 with kappa.
  Medians V10 / V10.1: amplitude 1.23 / 1.31, imaginary index 0.009 / 0.009,
  kappa 0.333 / 0.330.
- The stated uncertainty of the dry scattering changes too: a configured cut
  selects the submicron error model of the nephelometer (`isara.neph_regime`
  auto), as in ACTIVATE 2021 and 2022 and FIREX-AQ.

### v10: PACE-PAX (2026-12-18)

- New campaign file `ISARA_PACEPAX_2024_total_60s_V10.nc` (CIRPAS Twin Otter,
  14 flight days with retrievals; `CAMPAIGN_SCOUTING_2026-12.md`).
- First file whose retrieval size distribution has an aerodynamic sizer (APS
  above 0.95 um; `psd_instrument` and its comment) and no mobility sizer.
- Its "dry" state is the sampled one at `rh_dry_reference` (median 40%): the
  sizers sample at the nephelometer's RH, so scattering is not adjusted to 40%
  RH as it is elsewhere (`filters.dry_ref_rh = 100`).

## v10 addendum (2026-12-12): dry reference of the kappa-Kohler growth

No change of layout. One convention changes (`THEORY.md` Sect. 4, "Dry
reference"; `isara.kappa_dry_reference`, default `nephelometer`):

- `kappa` (ISARA) is referenced to 0% RH: the measured dry state is taken
  at the nephelometer RH and the growth is counted from it. V9 values are
  smaller by 7-28% in the campaign medians.
- `growth_factor_wet`, `growth_factor_ambient`: diameter ratio to the
  measured dry state, below 1 where the ambient RH is below the
  nephelometer RH. Ambient `*_modeled` products, `refractive_index_*_ambient`
  and their uncertainties follow. The wet (80% RH) and dry products are
  unchanged by the convention.
- New `/windowed/observations/rh_dry_reference` (percent): window-mean RH
  of the measured dry state, the nephelometer sample RH capped at
  `filters.dry_ref_rh`.
- New root attribute `kappa_dry_reference`; the `kappa` and growth-factor
  comments state the convention.
- A bundle is exported only under the convention it was fitted with
  (`run._check_bundle_kappa`). The V9 files are re-exported with the
  configs in `configs/v9/` (`isara.kappa_dry_reference = "zero"`); the
  configs in `configs/` are at V10.

### v10: composition added to `/observations/aerosol_composition` (2026-12-14)

- SEAC4RS: PALMS (NOAA single-particle mass spectrometer), 15 variables:
  number fractions of eight particle types, three mass fractions, sulfate
  neutralization, particle counts. 5 min segments on 23 flight dates.
  Merged frame `merged1sec_SEAC4RS_2013_V5.pkl` (V4 plus these columns).
- KORUS-AQ: SAGA mist chamber, 2 variables (`HNO3+submicron-NO3_SAGA`,
  `Sulfate_lt_1um_MCIC`), ~80 s cadence on 24 flight dates. Merged frame
  `merged1sec_KORUSAQ_2016_V4.pkl`. The sulfate has a `merge.valid_ranges`
  entry that removes the below-detection flag (880 values).
- The SAGA filter ions were already in V9 for both campaigns. In V9 they,
  and the AMS ratio variables, carry below-detection flags as numbers; V10
  does not (next section).
- A filter or 5 min sample is placed on the seconds around its midpoint
  only (about 15 s for the SAGA filters, 29 s for PALMS), not on its whole
  collection interval. Match it to other data by its midpoint.
- Variable names lose whitespace (`Sulfate_lt_ 1um_MCIC` in the header);
  `ug std m-3` is written as `ug m-3` with the basis in
  `measurement_conditions`.

### v10: FIREX-AQ, POLARA 0.4.0, optical-sizer flag (2026-12-15)

- New campaign file `ISARA_FIREXAQ_2019_PM2_60s_V10.nc`
  (`CAMPAIGN_NOTES_FIREXAQ.md`). No POLARA group yet.
- SEAC4RS `/windowed/retrievals/polara` is POLARA 0.4.0: the water content
  of its dry, wet and ambient states comes from DASH-SP, no longer from the
  LARGE f(RH). Values at the chamber RH are unchanged. New `kappa_chamber`
  and `frh550_implied`; `kappa_nocut` is gone. Its kappa is therefore not
  the same measurement as ISARA's (LARGE f(RH)) and is larger.
- `window_qc_flag` has a new bit 8, `no_optical_sizer_data_in_window`
  (declared in the FIREX-AQ file; no retrieved window of any other V10 file
  lacks the optical sizer).

### v10: missing values and detection-limit flags (2026-12-14)

V10 reads merged frames made with the fixed merge engine (`ISSUES.md`,
"Fixed 2026-12-14"). For every `/observations` variable:

- No missing-data indicator or detection-limit flag is stored as a number,
  and no value is interpolated toward one. In V9 and earlier, mask values
  at or below -777 before use; note that some contaminated values were
  positive (KORUS-AQ DACOM, wind direction).
- A value below or above the detection limit is missing; the state is not
  kept.
- Real values of -9 and -99 (temperatures, angles) are no longer deleted.
- Each valid run of a variable keeps its last second, and each slow sample
  is present at its own time even when its neighbours are missing.
- ACTIVATE: clock-alignment lags are recomputed and differ from V9 by 1 s
  on some date-groups; the optical data of 2021-05-25 are not shifted
  (V9: -22 s). ACTIVATE 2022 gains the flight day 2022-06-08.

## v9 addendum (2026-12-11): ambient T, P basis; DACOM CO; anchored PSD correction

Plan and as-built notes: `V9_AMBIENT_BASIS_PLAN.md` (Sect. 8); corrections
K1-K3: `CAMPAIGN_INTAKE.md` Sect. 2.

Basis. Every concentration and coefficient in the file is at ambient
temperature and pressure: `/observations`, `/windowed`, every `*_modeled`
product and all uncertainties. Columns archived at STP are converted once,
on the merged 1 Hz frame, with x_ambient = x_STP (P/P_ref)(T_ref/T) (static
P, T; each instrument's own standard state). Values therefore differ from
the STP-archived ICARTT files by that factor (medians 0.6-0.9; 0.25-0.3 at
DC-8 cruise), and from LARGE's `_amb` optical columns, which are at ambient
RH on the STP basis. Intensive products do not change.

Retrieval groups. `/windowed/retrievals` now holds one subgroup per
algorithm, mirrored under `/windowed_uncertainty/retrievals`:

- `/windowed/retrievals/isara`: everything that was in `/windowed/retrievals`
  through V8, unchanged in name and dimension. Readers of V8 files change
  the group path only (`scripts/*` accept both layouts).
- `/windowed/retrievals/polara`: POLARA, the polar-nephelometer phase-matrix
  retrieval (`polara/`, product polara-0.3.1), where a PI-Neph flew (SEAC4RS
  in V9; set with `polara.cycles_nc` in the config, written by
  `ASCENT_ACP/polara.py`). It is independent of ISARA: no sizer PSD and no
  ISARA output is used. The per-cycle file is built by the `polara` stage of
  `ASCENT_ACP.run` when the config names a run (`polara.run_name`);
  without one the file is used as it is.

POLARA group as delivered (2026-12-12).

- Dimensions, local to the group: `cycle` (one record per PI-Neph cycle,
  44-47 s; 2567 in SEAC4RS), `wavelength_polara` (473, 532, 671 nm),
  `radius` (16 nodes of dV/dln r, um).
- Placement: `flight_number`, `time_start`, `time_end`, `time_mid` (s since
  UTC midnight of the takeoff day, the root time convention),
  `window_index` (the 60 s window that contains the cycle midpoint; matches
  `/windowed/observations/window_index`), `latitude`, `longitude`,
  `altitude` (cycle means), `pineph_file_date`. Nothing is averaged onto
  the windows; a window holds one or two cycles.
- Retrieved state at the chamber RH (no suffix): `refractive_index_real`,
  `refractive_index_imag`, `ssa`, `scattering`, `absorption` (cycle,
  wavelength); `dvdlnr` (cycle, radius); `volume_fine`, `volume_coarse`,
  `spherical_fraction_coarse` (cycle). Each has `<name>_info` (share of the
  product that comes from the data) and `<name>_prior_dominated`.
- Humidified states from one kappa per cycle (LARGE f(RH), TSI 550 nm, 20
  to 80% RH, fitted with the retrieved state behind the nephelometer size
  cut): `<name>_dry` (20% RH), `<name>_wet` (80% RH), `<name>_ambient`
  (`relative_humidity_ambient`) for `scattering`, `ssa`,
  `refractive_index_real`, `refractive_index_imag` (since polara-0.3.1,
  2026-12-12: the chamber value over the cube of the radius growth, water
  taken as non-absorbing; its uncertainty is of ln, like that of the
  chamber value), `volume_fine`, `volume_coarse`, plus
  `growth_factor_<state>`, `kappa`, `kappa_nocut`, `kappa_source`,
  `frh550_meas`. Growth is applied to the spherical fraction only;
  absorption is assumed unchanged by water uptake, so there is one
  `absorption` for all states. Every state variable carries a `state`
  attribute.
- Diagnostics: `chi2_per_observation`, `n_observations`, `dfs`,
  `quality_flag` (1 where chi2/n > 5; the cycle is kept), `rh_water_flag`
  (1 where the chamber-to-dry correction exceeds the retrieval
  uncertainty), `refractive_index_imag_averaging_kernel`,
  `refractive_index_real_level_response`, `scattering_532_measured`,
  `temperature_chamber`, `pressure_chamber`, `relative_humidity_chamber`
  (PI-Neph chamber, not aircraft, values), `bc_volume_fraction`,
  `bc_source`, `level_source`, `calibration_group`.
- `/windowed_uncertainty/retrievals/polara`: `<name>` is the total 1-sigma
  uncertainty, `<name>_random` and `<name>_systematic` its two parts. The
  attribute `sigma_scale` says whether a sigma is absolute or logarithmic
  (sigma of ln x: `refractive_index_imag` and `dvdlnr`).
- Basis: the retrieval runs at the PI-Neph standard state (273.15 K,
  1000 hPa). Extensive values (`scattering*`, `absorption`, `volume_*`,
  `dvdlnr`, `scattering_532_measured`) and their absolute uncertainties are
  converted to ambient T, P at export with the cycle-mean factor
  (P/1000 hPa)(273.15 K/T) of the aircraft static state, and are fill where
  that state is missing over the whole cycle. `ambient_to_stp_factor`
  (cycle) returns them to 273.15 K, 1013.25 hPa like the rest of the file.
- Names: a variable of the cycles file is `<base>[_<state>][_<kind>]`;
  bases that are the same quantity as an ISARA product take its name
  (table `BASE` in `ASCENT_ACP/polara.py`), every other variable keeps the
  name `polara.export` gave it, so new fields come through without a code
  change. The global attributes of the cycles file are kept as `source_*`
  attributes of the group.
- Use: screen with `quality_flag == 0`; treat values with
  `<name>_prior_dominated == 1` as the prior (imaginary index, SSA and
  absorption at 671 nm in 99% of cycles, since there is no 660 nm PSAP);
  cycles with `relative_humidity_chamber` < 40 are the set comparable to
  the earlier drafts (fit quality is somewhat worse in the 978 cycles
  between 40 and 60%). Method and error model: `polara/PLAN.md` Sect. 11,
  `polara/ERROR_MODEL.md` Sects. 6.1f and 6.1g.

- Root: `measurement_basis` ("ambient temperature and pressure"); the root
  `comment` states the conversion.
- Per variable: `measurement_conditions` = `ambient` for every per-volume
  quantity; `source_measurement_conditions` (the label of the source, after
  any override); for converted variables `stp_reference` ("273.15 K,
  1013.25 hPa (from the header)") and `basis_conversion`. STP-labelled
  ratios and flags become `not_applicable`. Overrides keep
  `measurement_conditions_header` and `measurement_conditions_note`.
  `*_modeled` coefficients carry `measurement_conditions` too.
- New variable `ambient_to_stp_factor` = (1013.25 hPa / P)(T / 273.15 K):
  1 Hz under `/observations/state_nav`, window mean under
  `/windowed/observations`. Multiply by it to recover STP values.
- `/observations/row_qc_flag` bit 16 `missing_static_pt` (no static P or T
  and no archived factor, retrieval inputs STP-archived);
  `/windowed/observations/n_missing_static_pt`. Row QC thresholds are
  applied to the archived values, so window selection is that of V8.

Trace gases. DACOM CO (and CH4, N2O where archived) under
`/observations/trace_gas` for SEAC4RS, KORUS-AQ and DISCOVER-AQ
2013CA/2013TX/2014 (ppbv; SEAC4RS keeps `CO_Flag_DACOM` and drops the
LGR-filled values).

PSD correction (already in code since 1eb5f26): root attribute
`psd_correction_form`; `/windowed/retrievals/psd_correction_curvature`,
`psd_overlap_ratio`, `psd_common_factor`; ACTIVATE 2021/22 variant `PM3`.

## v8 addendum (2026-12-07) — per-window optical fit state; "modeled" products

Build spec `V8_CHANGES_SPEC.md`; theory `THEORY.md` Sect. 0; code
`ASCENT_ACP/fit_state.py`. Every product now comes from one fit state per
window (adjusted PSD, CRI with spectral IRI, kappa).

Removed from `/windowed/retrievals`: `{scattering,absorption,extinction,
ssa}_dry_calculated`, `scattering_dry_fit`, `absorption_dry_fit`,
`scattering_dry_closure_ratio` (approximately 1/`psd_correction_amplitude`
at 550 nm), `psd_scale_factor_fit`, `effective_radius_fit`,
`dndlogdp_wet`, `dndlogdp_ambient`, `surface_beyond_grid_{wet,ambient}`,
`cri_min_chi2`, `cri_n_accepted`, `refractive_index_{real,imag}_accepted_std`,
`kappa_min_chi2`, `kappa_std`. Removed from `/windowed_uncertainty/
retrievals`: `sizing_scale_shift` and the `*_calculated` sigmas.

Renamed: `*_{dry,wet,ambient}_calculated` and `*_dry_fit` ->
`{scattering,absorption,extinction,ssa}_{dry,wet,ambient}_modeled`
(the same four quantities in every state); uncertainty
`angstrom_exponent_{dry,ambient}_calculated` -> `..._modeled` (wavelength
pair = lowest/highest dry scattering channel, in the comment).

Added to `/windowed/retrievals`: `refractive_index_imag_spectral_slope`
(w; `refractive_index_imag[_wet,_ambient]` are now at 532 nm),
`psd_correction_scale`, `psd_correction_slope`, `psd_correction_amplitude`,
`psd_correction_amplitude_z`, `psd_correction_slope_z`,
`fit_residual_chi2`, `fit_dof`, `fit_quality_flag` (bits: 1/2 large
correction amplitude/slope, 4 PSD fit prior-limited, 8 exact fit, 16
coarse share > 0.1, 32 not converged, 64 IRI slope prior-limited, 128
extreme IRI slope), `coarse_scattering_fraction`; group attributes
`curvature_term_<sizer>` and `comment` (the fit-state description).
Added to `/windowed_uncertainty/retrievals`: sigmas of
`refractive_index_imag_spectral_slope`, `psd_correction_scale`,
`psd_correction_slope` and every `*_modeled` product (joint Laplace
budget; group comment).

Semantics: `retrieval_qc_flag` = 2 now means "alternation not converged
or residual chi^2 beyond its 99.9% quantile"; windows with the
large-correction bits are released. `uncertainty_flag` bit 4 (V7
min-chi2-near-gate) is unused. KORUS-AQ now has fit outputs and sigmas
(the V6/V7 uncertainty stage failed on every window: hard-coded 450 nm
Angstrom exponent). Config: `isara.fit_scale_prior_ln`, `fit_slope_prior`,
`iri_slope_prior`, `iri_ref_nm`, `fit_max_iter`; `psd.coarse_instrument_tag`,
`coarse_bins_csv`, `coarse_diameter`. ISARA_code merge dd1b9b8 (spectral
IRI, optional gates).

## v7 addendum (2026-12-03) — optical-sizer flag, nonlinear fit state, metadata fixes

Prompted by the SEAC4RS closure review (Qian Tan): the "calculated vs
measured" scatter splits by optical sizer (LAS-fallback windows ~0.6, UHSAS
windows drifting 0.8 -> 1.5 by flight).
- **`/windowed/observations/psd_optical_sizer`** (int32, fill -1):
  0 = primary sizer, 1 = fallback sizer, by the same >0.5 majority rule the
  retrieval uses (`sizebins.FALLBACK_MAJORITY`, shared with
  `isara_bridge.window_psd_source`). `flag_meanings` carry the instrument
  tags (`primary_UHSAS fallback_LAS`); the comment lists each sizer's
  calibration RI/wavelength and PSD nuisance priors. Written for every
  campaign (all 0 without a fallback).
- **`psd.optical_caveat` / `psd.fallback_caveat`** (config, free text):
  campaign-specific known biases appended to the flag comment. Set for
  SEAC4RS in both `seac4rs_2013_*full.json` configs.
- Metadata corrections: `cri_min_chi2` now states the chi^2 normalization
  actually used (`isara.chi2_sigma`; default full observation+model
  covariance, not "20% scattering"); `*_dry_fit`, `psd_scale_factor_fit`,
  `/windowed_uncertainty` group comment and the `dndlogdp` sigma list the
  PSD priors per sizer (fallback windows use `isara.fallback_*`, not the
  primary values); `sizing_scale_shift` no longer says "LAS" /
  "AmmSO4-calibrated labels"; every `*_calculated` comment states that it is
  the reported CRI on the RI-remapped, impactor-weighted archived PSD with
  no nuisance adjustment, and points to `*_dry_fit`.
- **Nonlinear fit state** (`uncertainty_propagation._iterated_map`,
  `_map_psd_state`): the PSD nuisance MAP is now solved by Gauss-Newton
  with the full forward model (V6 reported only the first linear step,
  whose linear prediction was ~2% (UHSAS) to ~8% (LAS) below the forward
  model of its own PSD state). `*_dry_fit` is Mie on that one PSD state at
  every output wavelength, consistent with `psd_scale_factor_fit`,
  `sizing_scale_shift` and `effective_radius_fit`; the nuisance term of
  the uncertainty budget uses the converged theta and its Laplace
  covariance.
- **`/channel_measured(wavelength)`** bitmask (1 dry scattering, 2
  absorption, 4 humidified target), referenced via `ancillary_variables`
  from the measured, calculated and fit coefficients; fit/calculated
  values at unflagged wavelengths are predictions of the same state.

## v6 addendum (2026-09-08) — optical-sizer fallback, RH source chain, fit r_eff

- **Optical-sizer fallback** (`psd.fallback_instrument_tag/_bins_csv/_cal_ri/
  _lambda_nm`): on 1 Hz rows where the primary sizer has no data in any grid
  bin, a fallback sizer sharing the same nominal bin centers (LAS backing
  UHSAS on the LARGE decade grid) fills the same grid slots
  (`sizebins.apply_optical_fallback`; the merged DataFrame is never mutated).
  New windowed var `psd_optical_fallback_fraction`; windows above 0.5 use the
  fallback's calibration in the RI sizing correction (states are now a
  {primary, fallback} pair selected per window) and the
  `isara.fallback_sizing_residual_lnd` / `isara.fallback_n_scale_sigma`
  priors. SEAC4RS recovers ~1380 windows on the 10 UHSAS-less flights.
- **Ambient-RH source chain** (`channels.rh_ambient_fallback_suffixes`,
  `rh_ambient_h2o_ppmv_suffix` + temp/press suffixes): direct RH columns in
  priority order, then RH derived from an H2O mixing ratio with static T/P
  (Alduchov-Eskridge es over liquid). `rh_ambient` long_name records the
  chain; stale hardcoded "(DLH)" wording removed.
- **`/windowed/retrievals/effective_radius_fit`**: r_eff of the
  counts-conserving RI-remapped PSD at the reported CRI with the MAP lnD
  shift applied (impactor-unweighted; directly comparable to dndlogdp
  moments).
- Outputs land in deployment-specific folders (ACTIVATE_2020/2021/2022, ...);
  all campaigns reprocessed with uniform version tag **V6**.

Previous status: v5 layout implemented 2026-09-02. Supersedes the flat single-group v1 file formerly produced by
`netcdf_export.py`, and adds a campaign-agnostic ICARTT→netCDF driver
(`ASCENT_ACP.run`). All decisions in §2 are as-built; run
`python -m ASCENT_ACP.run --config configs/activate_2021_full.json`.

## v5 addendum (2026-09-02) — group-local axes + metadata fidelity

1. **Group-local axes under `/observations`** (netCDF-idiomatic per-group
   coordinates; xarray `open_dataset(..., group=...)` gets a self-contained
   dataset). Each instrument family folds its per-wavelength variables onto
   its own `wavelength` dimension holding exactly the wavelengths it
   archives (PI-Neph 473/532/671; SEAC4RS optical 405–700 incl. CRDS and
   Abs660, which the root union excluded). Size-bin dimensions
   (`diameter_<tag>`) are created inside the owning family group. The root
   `wavelength` union remains for the `/windowed*` retrieval products.
2. **PI-Neph restructured**: `Real_*/Imag_*/SSA_*` → `refractive_index_real
   / refractive_index_imag / ssa (flight, time, wavelength)`; the 15
   `PSD-dNdlogr<N>` columns → `psd_dndlogr(flight, time, radius)` with the
   GRASP radius grid (0.05–2.24 um, parsed from header descriptions) as a
   coordinate.
3. **Wavelength-suffixed scalars are never size bins**: names matching both
   the `<TAG>_<NNN>nm` bin form and a per-wavelength quantity
   (`ext_dry_405nm`, `SSA_dry_700nm`) fold by wavelength. (SEAC4RS v2 wrote
   these as a bogus `dndlogd_dry` "size distribution" with 0.405–0.7 um
   "diameters" — that variable was optical extinction/SSA, not a PSD.)
4. **FCDP `cbinNN`/`nbinNN`** fold onto bin dimensions (edges parsed from
   the header descriptions' `( lo - hi um)` ranges); bin series whose units
   are not dN/dlogDp keep their own name/units instead of `dndlogd_*`.
5. **Full instrument-title prefix stripping** (meta/header titles are now
   prefix-match candidates), fixing `chemical_speciated_..._AMS_*`,
   `CRDS__*`, `measurements_of_H2O_v__DLH_*` residues — and thereby
   restoring ICARTT units/long_names for those variables (incl. SAGA
   `*_ug/m3` via a slash-aware header lookup). 3-field ICARTT variable
   lines promote their standardized-name prose to `long_name`.
6. **Units normalized** to one CF/udunits spelling per quantity
   (`none/unitless → 1`, `#/cm3 → cm-3`, `Percent → percent`, ...);
   original spelling kept in `icartt_units` when it differed.
7. **`/windowed/observations/window_index`**: sequential window id repeated
   at native cadence (fill outside windows) so window blocks can be
   recovered without run-length heuristics.
8. **Families**: `aerosol_size_dist` merged into `microphysical` (CN counts
   + size distributions are one family); optional `family_comment` map in
   the family JSON becomes the group `comment` (used for DASH-SP long-format
   semantics and the state_nav lat/lon provenance note).
9. Start/stop/mid time-of-day bookkeeping columns are omitted and recorded
   in the family group's `omitted_time_bookkeeping_columns` attribute.
10. Upstream (icartt_read_and_merge): time-column detection now vetoes
    name-only matches whose header units are not time-like — SEAC4RS
    AMS-60S species (`*_lt_1um_*`: OA/SO4/NO3/NH4/Chl + prec/DL, 15
    columns) were being dropped as "local time" columns and one of them
    was picked as the AMS time base. SEAC4RS must be RE-MERGED before the
    next pipeline run to recover AMS composition.
11. Deferred (in todo_reed.txt): replacing the repeat-at-cadence windowed
    representation with a true `window` dimension.
12. **Ratio kappa objective (2026-09-03, code only — no campaign reprocessed
    yet)**: `isara.kappa_objective = "ratio"` (new default) makes the kappa
    stage fit the forward-modeled scattering ENHANCEMENT (wet/dry at the
    retrieved CRI) to the synthesized-wet/measured-dry target instead of
    the absolute wet coefficient. Under the old absolute fit, with the CRI
    posterior bounded by its grid/prior, kappa was the only remaining
    amplitude degree of freedom and absorbed the full dry-closure error:
    SEAC4RS LAS closure ~0.61 inflated kappa to ~0.30 median while UHSAS
    closure ~1.06 gave ~0.05 — the entire LAS/UHSAS kappa split. The ratio
    framing is what the wet_sigma budget and the uncertainty module already
    assumed (calibration and PSD nuisances cancel in the wet/dry pair), so
    it also makes the retrieval self-consistent. New QC diagnostic
    `/windowed/retrievals/scattering_dry_closure_ratio(flight, time,
    wavelength)` = MOPSMAP-calculated/measured dry scattering; group attr
    `kappa_objective` records which fit produced the file (derived from
    bundle evidence, so old absolute bundles re-exported with new code are
    labeled correctly). ISARA_code: `Retr_PSD(kappa_fit=...)`,
    `Retr_kappa(dry_closure=...)`, output key
    `kappa_dry_closure_{wvl}_unitless`.
13. **Negative-kappa grid extension (2026-09-03, code only)**:
    `isara.kappa_min = -0.10` (new default) extends the kappa search grid
    slightly negative so windows whose synthesized wet/dry enhancement
    target is < 1 (gamma noise around f~1; thick smoke) retrieve an
    honest EFFECTIVE near-zero/negative kappa instead of hard-failing,
    and so the chi2-wmean posterior is not truncated (biased high) at 0.
    Negative kappa is statistical, not literal water loss: humidified-
    state products (dndlogdp_wet/ambient, wet/ambient CRI, growth
    factors) are computed only for kappa >= 0 (NaN otherwise, attempt
    flag still 2), and ISARA excludes grid candidates whose kappa-Kohler
    gf^3 falls below 0.3 at the fit RH (gf^3 <= 0 would be complex; small
    gf^3 diverges in the water-volume-mixing RI). The kappa variable
    carries a comment documenting the sign convention. 2-flight test:
    kappa success 56 -> 133/133; 83 windows in [-0.032, 0), all with
    E < 1; no pile-up at the -0.1 floor.
14. **IRI posterior fix (2026-09-03, code only, ISARA_code)**: chi2-wmean
    weights are corrected by the per-candidate grid cell width (uniform
    quadrature measure) so the quasi-zero IRI decade points no longer act
    as a density-spike prior; IRI is reported as the posterior MEDIAN
    (boundary-robust for the one-sided IRI >= 0 axis); IRI ladder gains
    2.5e-4/5e-4/7.5e-4. Diagnosed from absorption closure stratified by
    IRI (ACTIVATE 2020: 0.56 low-IRI tercile vs 0.87 high — the pulled
    mean under-forecast absorption in clean air; same truncation disease
    as kappa-at-0). RRI/kappa stay posterior means (uniform grids,
    no-op). 2-flight SEAC4RS: abs closure 0.558 -> 0.638, low-IRI
    depression eliminated. Context: RRI posterior std per window is
    0.0286 vs uniform-grid prior std 0.0287 — the per-window likelihood
    is flat in RRI (nuisance-parallel), so the reported RRI is the grid
    prior mean (rri_min+rri_max)/2 with ~±0.002 tilt; the SSA offsets in
    the v4 files are the sca-vs-abs closure differential, not spectral-
    flatness or IRI errors.
15. **Sizer-specific N-scale prior + MAP-fit PSD outputs (2026-09-03,
    code only)**: `isara.n_scale_sigma` (default 0.10 = the old hard-
    coded value; LAS campaign configs — SEAC4RS submicron, ACTIVATE
    2020/2021 — set 0.20 after the SEAC4RS LAS dry-closure ~0.6 finding;
    UHSAS keeps 0.10). Threads into the CRI-stage obs_cov and the
    uncertainty stage (whose nuisance secants previously hard-coded
    10%). New /windowed/retrievals outputs from the uncertainty stage's
    existing nuisance-MAP solve (theta_hat): `psd_scale_factor_fit`
    (MAP multiplicative concentration factor, 1 + theta*sigma_N),
    `scattering_dry_fit` and `absorption_dry_fit` (first-order forward
    coefficients at the retrieved CRI and the MAP-adjusted PSD — the
    "fit PSD" state; residual vs measured should be at instrument level
    when the nuisance model is adequate). Makes the implicit joint
    retrieval over (CRI, PSD amplitude, lnD shift, impactor params)
    explicit; the archived dndlogdp is never modified. The lnD MAP was
    already exported as /windowed_uncertainty/retrievals/
    sizing_scale_shift.

## v4 addendum (2026-08) — layout + science changes on top of v3

1. **One shared root `wavelength` dimension** (sorted union of every measured,
   humidified, and validation wavelength; ACTIVATE: 450, 470, 532, 550, 660,
   700 nm). Every per-wavelength variable family is merged onto it and holds
   fill at wavelengths it does not cover (compresses to ~nothing):
   - `/observations/optical`: `Sc*/Abs*/Ext*/SSA*` columns →
     `scattering_submicron`, `absorption_total`, `extinction_submicron[_amb]`,
     `ssa[_amb]`, `scattering_submicron_amb` (member ICARTT columns listed in
     `source_column`; color token stripped from `icartt_standard_name`).
   - `/windowed/observations` measured means (`scattering_dry_measured`, …).
   - `/windowed/retrievals` forward calcs:
     `{scattering,absorption,extinction,ssa}_{dry,wet,ambient}_calculated`.
2. **Root georeferencing coordinates** `latitude`/`longitude`/`altitude`
   (native cadence, from state_nav); every `(flight, time)` data variable
   carries a CF `coordinates` attribute pointing at them so generic tools
   (e.g. Panoply) can georeference variables in any group.
3. **`/windowed` split** into `/windowed/observations` (window QC flag +
   reject counters, PSD bin coordinates, QC-valid measured window means,
   synthesized humidified/ambient scattering, window-mean nav) and
   `/windowed/retrievals` (ISARA outputs only).
4. **All optical coefficients in Mm⁻¹** (v3 stored the windowed ones in m⁻¹).
5. **Three humidity states for retrieval products.** dry = as measured
   (growth factor 1); wet = fixed `filters.wet_rh` (80 % RH, the kappa
   constraint state); ambient = window-mean DLH `RHw_DLH` (`rh_ambient`,
   with `rh_ambient_std`, `n_ambient`). Ambient policy: seconds with RH >
   `filters.ambient_rh_max` (96 %, the effective ceiling recovered from
   LARGE's own ambient products) or without DLH data are **NaN, not capped**;
   windows need ≥ `window.min_ambient_points` usable seconds. Per state the
   file carries the full forward-calculated optical set (item 1), the
   humidified CRI (`refractive_index_real/imag_{wet,ambient}`, water
   volume-mixing, spectrally flat) and `growth_factor_{wet,ambient}`.
   `scattering_ambient_synthesized` is the per-second gamma adjustment to
   ambient RH, window-averaged — directly comparable to LARGE
   `Sc550_submicron_amb` (see `scripts/validate_ambient.py`).
6. **Humidified PSDs** `dndlogdp_{wet,ambient}` on the dry bin grid (dim `dp_mid`):
   bulk-kappa growth is a uniform log-diameter shift, remapped back onto the
   dry bin edges conserving **surface area** exactly (number/volume only
   approximately); surface grown past the last bin edge is reported in
   `surface_beyond_grid_{wet,ambient}` instead of being clipped
   (`ASCENT_ACP/humidify.py`).
7. **CRI retrieval diagnostics**: `cri_n_accepted`,
   `refractive_index_real/imag_accepted_std` (size and spread of the
   accepted-candidate set whose mean is the reported CRI). The dry RRI search
   grid is configurable (`isara.rri_min/max/step`).
8. Requires the companion ISARA_code update (RH_ambient / out_wvl /
   humidified_optics / accepted-set diagnostics).
9. Regression tooling: `scripts/compare_nc_versions.py` (dump/diff with an
   explicit rename/scale/wavelength-slice map) verified every V3 variable maps
   into V4; `baselines/` holds the V3 reference dumps and the V3→V4 map.
10. **Size dimensions are coordinate variables** (2026-08-26, pending rerun):
    the windowed PSD dim is `dp_mid` (was `psd_bin`) and the native PSD dims
    are `diameter_smps`/`diameter_las` (were `size_*`), each named after its
    bin-center-diameter variable so plots come out against diameter, not bin
    index. All `dN/dlogDp` variables share the units string `cm-3`; where the
    ICARTT original differed (`#/cm^3`) it is kept in `icartt_units`.

## v3 addendum (2026-07) — layout changes on top of the v2 design below

The group tree of §4 is unchanged, but v3 (`…_V3.nc`) restructures the axes
and several variable families:

1. **(flight × time) grid replaces the epoch time axes.** `flight` is the
   flight number in takeoff order within the campaign year (same-day `_L1/_L2`
   ICARTT files are separate flights); `time` is **seconds since UTC midnight
   of that flight's takeoff day** (extends past 86 400 if a flight crosses
   midnight). Root coords: `flight`, `time`, `flight_id`, `flight_date`,
   `midnight_epoch`, `takeoff_time`, `landing_time`. Absolute time of a sample
   = `midnight_epoch(flight) + time`.
   Flight envelopes come from the marker instrument's ICARTT files
   (`merge.flight_marker_instrument`, e.g. `ACTIVATE-SUMMARY`); without them,
   data-presence gap detection (`ASCENT_ACP/flights.py`). Merged rows outside
   every envelope are **dropped**: the merge engine nearest/linear-fills up to
   ~72 min beyond each instrument's real coverage, so those rows (e.g. the
   hours between two same-day flights) are synthetic, not measurements.
2. **No coarse time dimension.** The 60 s products (`/windowed` QC flag +
   counts, `/windowed/retrievals`) are repeated at the native cadence on the
   same (flight, time) grid (`cell_methods` notes the 60 s window).
3. **Per-bin columns are compacted** into one variable per instrument
   (`dndlogd_smps/las/cdp/cas/fcdp[…_mean/_std]`) with a `size_<tag>` dimension
   and **bin-center radius** coordinate (`radius_<tag>`, µm) plus companion
   `diameter_<tag>`, `radius_lower/upper_<tag>`. Bin sizes are parsed from the
   ICARTT headers (per-variable `bin_center_X um` descriptions, FCDP
   `OTHER_COMMENTS` edge lists, SMPS/LAS nm bounds lines), falling back to the
   packaged `data/*_bins.csv`.
4. **Per-variable metadata from the source ICARTT headers**
   (`ASCENT_ACP/icartt_headers.py`): `units`, `long_name` (header description),
   `icartt_standard_name`, and `measurement_conditions` = `STP` | `ambient` |
   `not_applicable` | `unspecified`. Audited for ACTIVATE 2020+2021: **all
   quantitative aerosol variables are STP** (optical, SMPS/LAS, CCN, AMS,
   PILS); cloud probes (CDP/CAS/FCDP) are ambient as physically appropriate;
   mole fractions / ratios / flags / state-nav are `not_applicable`.
5. **No 60 s means of the raw variables.** The `/windowed/raw` group of the
   v2 design (decision B below) is **removed**: a 60 s window mean of a raw
   variable, repeated back at the native cadence, is redundant against the same
   variable already carried at native cadence in `/observations`. Only the
   ISARA retrieval inputs/outputs — which genuinely need a windowed form —
   remain under `/windowed`. (Consequence: the vector-averaged 60 s wind that
   briefly lived in `/windowed/raw/state_nav` is gone with it; instantaneous
   `Wind_Speed`/`Wind_Direction` remain in `/observations/state_nav`. Restoring
   a windowed vector-mean wind, if wanted, is a small dedicated add-back.)
6. The `composition` family is renamed **`aerosol_composition`** (avoids
   confusion with trace-gas composition).
7. Written by a streaming netCDF4 writer (one variable at a time, per-bin
   slices for 3-D) so memory stays flat despite the dense flight×seconds grid;
   `/clock_alignment` is unchanged (appended via xarray).

## 1. Goals

1. **Carry every variable from the merged pickle through to the netCDF**, at
   full time coverage (every timestep, regardless of QA), even for variables
   ISARA never touches.
2. Provide those variables at **both** their native cadence **and** as 60 s
   window averages, alongside the QA flags and ISARA retrievals.
3. The QA flag (Kacenelenbogen 2022 row + window checks; `QA_CRITERIA.md`
   §2–3) is **recorded** in the file and **gates ISARA** — a skipped retrieval
   becomes a bad-data flag + fill value, no window dropped.
4. Record the clock-alignment shift as provenance (a `(date × shift_group)`
   table + a per-variable `shift_group` attribute). This is **not** the same as
   the row/window QA.
5. **Run in one pass from ICARTT to netCDF for any campaign**, saving the
   intermediate pickles as checkpoints so a mid-run failure is recoverable and
   resumable. Nothing campaign-specific is hardcoded — it all comes from config.

## 2. Resolved decisions

| # | Decision | Choice |
|---|---|---|
| A | Raw-variable time resolution | **Native cadence** (detected at runtime, never assume 1 Hz) |
| B | Also emit 60 s averages of **all** raw vars | ~~Yes → `/windowed/raw`~~ **Reversed in v3** (addendum §5): redundant against native `/observations`; group removed |
| C | Output filename | bump `…_V1.nc` → **`…_V2.nc`** → **`…_V3.nc`** |
| D | Fill for skipped retrievals | **NaN** (CF `_FillValue`) |

## 3. Grounding facts (verified against 2021 data)

- Merged pickle: **1 Hz, 235 columns, ~1.04 M rows/year**, tz-aware UTC index.
  Native cadence is **not guaranteed** 1 Hz — detect from the index.
- All 235 columns map cleanly to **16 ICARTT instrument titles** (0 unmatched),
  collapsing to **8 logical families** (§5).
- `meta` holds **per-instrument** fields (`Data_Info`, `Instrument_Info`,
  `PI_Info`, `Uncertainty`, `Revision`, `Stipulations`, `Institution_Info`),
  keyed by title. **No per-variable units** exist in `meta`.
- Clock shifts apply to **4 shift_groups** only (Optical, AMS, AMS-CVI, CCN per
  `variable_shift_table.csv`); other columns are unshifted/reference. Applied
  shift varies **per flight date** (`shift_diagnostics_*.csv`).
- Toolchain: **xarray 2026.2.0 (`xr.DataTree`)** + **netCDF4 1.7.2** → native
  hierarchical groups via `DataTree.to_netcdf()`.
- The current merge (`run_full_activate_merge.py`) is ACTIVATE-specific: a
  hardcoded instrument list, `*_HU25_YYYYMMDD_R#.ict` filename regex, source
  dir, and per-date master timeline. Generalizing this is the bulk of goal 5.

## 4. Group layout

Three top-level groups. The 60 s products share one `time` coordinate by living
under a common `/windowed` parent (DataTree children inherit parent coords).

```
/  (root: global attrs + provenance only)
│
├── observations/                 dim: time_obs (native cadence, ~1.04M)
│   ├── time_obs                   (coord, UTC)
│   ├── row_qc_flag                bitmask @ native cadence (the 1 Hz QA)
│   ├── optical/                   20 vars
│   ├── microphysical/             1  var
│   ├── aerosol_size_dist/         64 vars (SMPS 34 + LAS 30) + bin-diameter coords
│   ├── aerosol_composition/       38 vars (AMS 29 + PILS 9)
│   ├── ccn/                       2  vars
│   ├── cloud_probes/              90 vars (CDP 34 + CAS 34 + FCDP 22)
│   ├── trace_gas/                 7  vars
│   └── state_nav/                 13 vars
│
├── windowed/                     dim: time (window center, ~17k) + time_bnds  [shared]
│   ├── time, time_bnds            (coords, inherited by children below)
│   ├── window_qc_flag             ← QA flag that gates ISARA (bitmask, 0=good)
│   ├── n_valid, n_cloudy, n_inlet_bad, n_low_signal, n_low_ssa
│   │
│   ├── retrievals/                ISARA + QC-valid-only measured optical means
│   │   ├── wavelength_sca/abs, dp_mid (size coord), dp_lower/upper  (coords/labels)
│   │   ├── scattering_dry(+std), absorption(+std), ssa, scattering_humidified, …
│   │   ├── dndlogdp               window-mean PSD
│   │   ├── refractive_index_real/imag, kappa
│   │   ├── <*_calculated_*>       MOPSMAP optics (dry/wet sca/abs/ext/SSA per wvl)
│   │   ├── attempt_flag_cri, attempt_flag_kappa
│   │   └── retrieval_qc_flag      ← NEW: why a retrieval is fill (§7)
│   │
│   └── raw/  ── REMOVED in v3 (addendum §5): raw vars live only in
│              /observations at native cadence; no 60 s repeat of them.
│
└── clock_alignment/              dims: flight_date (~43), shift_group (4+)
    ├── flight_date, shift_group       (coords)
    ├── applied_shift_s                (flight_date × shift_group)
    ├── peak_r, n_valid, monotonic_halfwidth_s, decision_code
    ├── decision, reason               (string, flight_date × shift_group)
    └── attrs: MIN_N_VALID, MIN_PEAK_R, MIN_MONOTONIC_HALFWIDTH_S, MAX_SHIFT_S, …
```

**Two kinds of 60 s mean, on purpose:** `windowed/retrievals` optical means are
over **QC-valid 1 Hz rows only** (the ISARA inputs, unchanged from v1).
`windowed/raw` means are **unconditional** (all rows in the window) with an
`n_points` count, so the passthrough is a faithful straight average. Both are
labelled in their `long_name`/`cell_methods` so they're never confused.

## 5. Instrument → family map (235 cols, exhaustive)

| Family | ICARTT instrument title(s) | n |
|---|---|---|
| `optical` | In-situ_optical_aerosol_measurements | 20 |
| `microphysical` | In-situ_microphysical_aerosol_measurements | 1 |
| `aerosol_size_dist` | SMPS (34) + TSI_LAS (30) | 64 |
| `aerosol_composition` | Aerodyne_HR-ToF_AMS (29) + PILS_IC (9) | 38 |
| `ccn` | DMT_CCN_Counter | 2 |
| `cloud_probes` | DMT_CDP (34) + DMT_CAS (34) + SPEC_FCDP (22) | 90 |
| `trace_gas` | CO2 + CH4 + CO + UV_Ozone + DLH_H2O | 7 |
| `state_nav` | In-situ_state_and_aircraft_measurements | 13 |

Keyed by **longest-prefix match** of column name against `meta['Data_Info']`
titles. Stored as a **per-campaign** data file
`ASCENT_ACP/data/<campaign>_instrument_families.json` (ACTIVATE shipped;
falls back to one-family-per-title if a campaign has no map). Unknown titles →
`other/` group + logged warning.

## 6. Raw variable metadata

- **long_name**: column short-name with the instrument-title prefix stripped.
- **units**: best-effort parse from the instrument's `Data_Info` ICARTT header;
  omitted (not guessed) if unparseable.
- **shift_group**: from `variable_shift_table.csv`; vars not in the table get
  `"none"`. Points into `/clock_alignment`.
- dtype preserved (floats → float32 on write; integer flags kept integer).
- Each `observations/<family>` and `windowed/raw/<family>` subgroup gets
  group-level attrs from `meta` (`PI_Info`, `Institution_Info`, `Uncertainty`,
  `Revision`, `Stipulations`, `Instrument_Info`).

## 7. QA + retrieval bad-data semantics

- **Row QC (native)** → `observations/row_qc_flag` bitmask (1 cloudy, 2
  inlet_bad, 4 low_signal, 8 low_ssa; 0 = valid) with `flag_masks`/
  `flag_meanings`. Retained for every timestep.
- **Window QC (60 s)** → `windowed/window_qc_flag` (bitmask from `windows.py`;
  0 = good). **Gates ISARA.**
- **ISARA gating**: runs only where `window_qc_flag == 0`. Elsewhere
  `refractive_index_*`, `kappa`, `*_calculated_*` are `_FillValue` and
  `retrieval_qc_flag` says why:
  - `0` retrieved OK
  - `1` not attempted — failed window QA
  - `2` attempted but ISARA failed (e.g. < 2 valid PSD bins)
  `attempt_flag_cri`/`attempt_flag_kappa` retained for the CRI-vs-kappa split.
  No window is dropped.

## 8. Clock-alignment provenance group

From `shift_diagnostics_<basename>.csv`, pivoted to `(flight_date, shift_group)`:
`applied_shift_s` (= `optimal_shift_s` where `decision==APPLY`, else 0 with a
`decision_code`/`reason` to disambiguate), `peak_r`, `n_valid`,
`monotonic_halfwidth_s`, `decision_code` (0 SKIP / 1 APPLY), string
`decision`/`reason`. Group attrs record the acceptance thresholds. Per-variable
`shift_group` attr links each raw var to its row here for a given date.

## 9. Single-pass, campaign-agnostic driver

New top-level driver: **`python -m ASCENT_ACP.run --config <campaign>.json
[--years …] [--dates …] [--from-stage merge|align|retrieve|export] [--force]`**
that chains all four stages and **checkpoints to pickle between each**, so a
crash (or `--max-windows` debug run) resumes without redoing finished work.

Stages and checkpoints (all paths derived from config, per year):

| Stage | Input | Output checkpoint | Skip-if-exists key |
|---|---|---|---|
| 1 merge | ICARTT dir | `merged_<campaign>_<year>.pkl` + `_meta.pickle` | both exist |
| 2 align | merged pkl | `merged_<campaign>_<year>_timeShifted.pkl` + `shift_diagnostics_*.csv` | both exist |
| 3 retrieve | shifted pkl | `results_<campaign>_<year>.pkl` (windows+QA+ISARA bundle) | exists |
| 4 export | results + shifted + meta + diag | `ISARA_<campaign>_<year>_<variant>_<win>s_V2.nc` | exists |

- **Resume**: each stage checks for its checkpoint and skips unless `--force` or
  `--from-stage` names it or an earlier one. A stage that partially fails leaves
  no checkpoint, so it re-runs cleanly.
- **Campaign-agnostic merge**: the ACTIVATE-specific bits in
  `run_full_activate_merge.py` (instrument list, `*_HU25_YYYYMMDD_R#.ict` regex,
  per-date memory-safe timeline) move into a config-driven `merge` stage:
  - `MergeConfig`: `icartt_dir`, `instruments` (list), `filename_regex` (with
    named `date`/`instr` groups), `master_timeline_per_date` (bool),
    `merge_mode`, `n_workers`, `exclude_regexes`.
  - Memory-safe per-date merging stays the default (a year-long 1 s grid blows
    25 GB RAM); flights are assumed not to cross UTC midnight (logged if they do).
- **Generality**: channel suffixes (`varmap`), PSD bin CSVs, instrument-family
  map, and shift table are already (or become) config/data files keyed by
  campaign. The existing shell scripts (`run_*_activate*.sh`) become thin
  wrappers that just call `ASCENT_ACP.run` with a campaign config, or are
  retired.

The shell-script staging (`run_full_activate_overnight.sh`,
`run_2021_activate.sh`) is preserved as a fallback but the single driver becomes
the supported path.

### 9.1 Reuse boundary (what is and isn't touched)

The proven path **to the time-aligned pickle is not rewritten**:

- **Unchanged, called as-is:** `icartt_read_and_merge.icartt_merger()` (the
  merge engine, incl. the sub-second CDP fix) and `apply_clock_alignment.py`
  (cross-correlation, thresholds, shift application, diagnostics CSV,
  `_timeShifted.pkl`). The driver invokes alignment verbatim and consumes the
  identical pickle it already produces — output is byte-identical to today.
- **Generalized (wrapper only):** `run_full_activate_merge.py` → config-driven
  `merge.py`. Only its ACTIVATE-hardcoded surface (instrument list, filename
  regex, source dir, per-date timeline) becomes config; the per-date
  memory-safe loop and the `icartt_merger()` call inside are unchanged.
- **New:** everything after the time-aligned pickle (raw passthrough, dual-grid
  windowing, QA carry-through, grouped netCDF export) and the `run.py` driver.

## 10. Code changes

| File | Change |
|---|---|
| `ASCENT_ACP/run.py` | **New** — the single-pass driver/CLI (§9), stage checkpointing + resume. |
| `ASCENT_ACP/merge.py` | **New** — config-driven generalization of `run_full_activate_merge.py` (per-date memory-safe merge). |
| `ASCENT_ACP/netcdf_export.py` | Rewrite `to_dataset` → `build_datatree(...)` returning `xr.DataTree`; `write()` → `DataTree.to_netcdf` with per-node encoding. |
| `ASCENT_ACP/windowing_raw.py` | **New** — unconditional 60 s mean/std/count of all raw columns by family (`windowed/raw`). |
| `ASCENT_ACP/data/ACTIVATE_instrument_families.json` | **New** — title→family map + family order. |
| `ASCENT_ACP/config.py` | Add `MergeConfig`; `PathsConfig`: `icartt_dir`, `shift_diagnostics_csv`, `shift_table_csv`, checkpoint stems. New `OutputConfig`: compression, float32, `emit_windowed_raw` (default true). |
| `ASCENT_ACP/pipeline.py` | Keep `df`+`masks` past windowing; load shift diagnostics; feed exporter. Stays callable as the stage-3/4 core invoked by `run.py`. |
| `ASCENT_ACP/results.py` | Add `retrieval_qc_flag` derivation. |
| `configs/activate_2020_full.json`, `…2021_full.json` | Add merge block, shift CSV paths, output block. |
| `tests/` | `test_netcdf_groups.py` (group tree, native-cadence detection, fill/flag logic, family completeness = every column in exactly one family); `test_merge_config.py`; `test_resume.py` (stage skip-if-exists). |

`windows.py`, `filtering.py`, `isara_bridge.py`, `sizebins.py`, `plots.py`
unchanged. The `results.save_checkpoint` pickle stays, so `plots.py` and the
sanity scripts keep working.

## 11. Size / performance

`observations` ~1.04 M × 235 float32 ≈ 1 GB uncompressed; `windowed/raw` adds
~17 k × 470. With `zlib` level 4 + per-day time chunking, expect a few hundred
MB/year total. Peak RAM at export holds the source `df` + the DataTree; if tight,
write `observations` family-by-family in append mode. The per-date merge already
bounds merge-stage memory.

## 12. Remaining minor confirmations (non-blocking; sensible defaults chosen)

- `windowed/raw` means are **unconditional** (all rows) + `n_points`, distinct
  from the QC-valid-only retrieval means. (Alternative: also emit valid-only —
  doubles raw 60 s vars; default off.)
- Resume granularity is **per stage per year** (not per flight date). Finer
  per-date resume can be added later if a single date's failure proves common.

## 12. V5-V9 addendum (2026-08-31)

Successive same-schema-family releases after V4 (all in `isara_output/`;
full narrative in `THEORY.md` and `todo_reed.txt`):

- **V5**: FCDP cloud-filter units fix (~6x more valid windows); table
  forward engine; chi2-weighted-mean estimator (new
  `/windowed/retrievals` variables `cri_min_chi2`, `kappa_min_chi2`,
  `kappa_std`; the `*_accepted_std` variables become posterior-weighted
  stds); `dp_mid`/`diameter_*` coordinate dims and unified `cm-3` PSD
  units (Sect. 10); submicron cut moved to 0.75 um geometric.
- **V6**: sharp submicron cut replaced by impactor penetration weighting
  (retrieval-side only). New `/windowed/observations/impactor_penetration`
  (on `dp_mid`) and global `impactor_*` attrs; 2021 grid extends to the
  ~1% penetration point. 2020 unchanged bit-for-bit.
- **V7**: instrument sigma models gate/weight the chi^2; new top-level
  group `/windowed_uncertainty/{observations,retrievals}` mirroring
  `/windowed` names and dims with 1-sigma values, plus
  `uncertainty_flag` (bitmask: rri/iri near grid edge, min chi^2 near
  gate, large ambient growth).
- **V8**: generalized covariance chi^2 (measurement + correlated model
  nuisances; `isara_chi2` semantics of `cri_min_chi2` change to the
  marginal reduced chi^2). Retrieved values shift: 2021 RRI un-rails.
- **V9**: joint-posterior uncertainty accounting (sigmas only; values
  identical to V8). New `/windowed_uncertainty/retrievals/
  sizing_scale_shift` diagnostic (posterior lnD shift of the PSD);
  wet-channel sigma ratio-based. `angstrom_exponent_{dry,ambient}_
  calculated` sigmas include cross-wavelength correlations.

Provenance: every file embeds the resolved `config_json`, both repo git
SHAs, `isara_forward_engine`, `isara_estimator`, and the impactor/psd
attrs; `references` cites Kacenelenbogen 2022, Gasteiger & Wiegner 2018,
Schlosser et al. 2025.
