"""Configuration dataclasses for the ASCENT-ACP processing pipeline.

A single :class:`PipelineConfig` drives the full chain:
merged pickle -> filtering -> window averaging -> ISARA retrieval -> netCDF.
Configs round-trip to JSON (see ``configs/activate_*.json``) and the resolved
JSON is embedded in the output netCDF for provenance.
"""

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

_PACKAGE_DATA = Path(__file__).parent / "data"


@dataclass
class PathsConfig:
    input_pkl: str = ""
    meta_pickle: str = ""
    output_dir: str = "."
    isara_code_dir: str = "/Users/wrespino/Synced/Local_Code_MacBook/ISARA_code"
    mopsmap_executable: str = (
        "/Users/wrespino/Synced/Resources/GeneralSoftware/MOPSMAP/mopsmap/mopsmap"
    )
    optical_dataset_dir: str = (
        "/Users/wrespino/Synced/Resources/GeneralSoftware/MOPSMAP/mopsmap/optical_dataset/"
    )
    scratch_dir: str = "/tmp/ascent_acp_scratch"  # cwd for MOPSMAP temp files
    lut_cache_dir: str = ""  # optics LUT cache; "" -> <output_dir>/lut_cache
    # Clock-alignment provenance (the /clock_alignment netCDF group). Empty
    # diagnostics path -> derive "shift_diagnostics_<input_pkl_basename>.csv".
    shift_table_csv: str = ""       # variable -> shift_group table
    shift_diagnostics_csv: str = ""  # per (date x shift_group) applied shifts
    family_map_json: str = ""       # "" -> data/<campaign>_instrument_families.json


@dataclass
class ChannelConfig:
    """Column-name suffixes (resolved against the merged DataFrame by varmap)
    and the wavelength layout passed to ISARA."""

    sca_suffixes: dict = field(
        default_factory=lambda: {
            "450": "Sc450_submicron",
            "550": "Sc550_submicron",
            "700": "Sc700_submicron",
        }
    )
    abs_suffixes: dict = field(
        default_factory=lambda: {
            "470": "Abs470_total",
            "532": "Abs532_total",
            "660": "Abs660_total",
        }
    )
    ssa_suffixes: dict = field(
        default_factory=lambda: {
            "450": "SSA_450nm",
            "550": "SSA_550nm",
            "700": "SSA_700nm",
        }
    )
    # Nephelometer sample-RH column; "" = not archived for this campaign,
    # assume the constant rh_sc_assumed_percent instead (the reported dry
    # scattering is then taken at that RH for gamma adjustments).
    rh_sc_suffix: str = "RH_Sc_submicron"
    rh_sc_assumed_percent: float = 30.0
    rh_ambient_suffix: str = "RHw_DLH"  # ambient RH over liquid water (DLH)
    # Ambient-RH fallback chain: direct RH columns tried in order wherever
    # the primary is missing, then (last resort) RH derived from a water
    # vapor mixing ratio plus static temperature/pressure:
    #   e = ppmv*1e-6 * P;  RH = 100 * e / es_liquid(T)  (Alduchov-Eskridge)
    # All three derived suffixes must resolve for the derived source to be
    # used. Empty strings/list disable the fallbacks.
    rh_ambient_fallback_suffixes: list = field(default_factory=list)
    # Nephelometer channel QC (CAMPAIGN_INTAKE.md K2): channels removed from
    # the fit on given UTC dates ("*" = every date). Entries:
    # {"dates": ["2014-07-31", ...] or "*", "drop_sca_nm": [700], "reason": ...}
    channel_qc: list = field(default_factory=list)
    rh_ambient_h2o_ppmv_suffix: str = ""
    rh_ambient_temp_c_suffix: str = ""
    rh_ambient_press_hpa_suffix: str = ""
    gamma_suffix: str = "gamma550"
    frh_suffix: str = "fRH550_RH20to80"
    ae_suffix: str = "AEscat_450to700nm"
    inlet_flag_suffix: str = "InletFlag_LARGE"
    n_cdp_suffix: str = "N_CDP"
    lwc_cdp_suffix: str = "LWC_CDP"
    n_fcdp_suffix: str = "N_FCDP"
    lwc_fcdp_suffix: str = "LWC_FCDP"
    # PI-provided cloud flag column (0 = clear, >=1 = cloud, NaN = unknown);
    # "" disables. Used alongside/in place of the probe thresholds.
    cloud_flag_suffix: str = ""
    lat_suffix: str = "Latitude"
    lon_suffix: str = "Longitude"
    alt_suffix: str = "GPS_altitude"
    # multiply the altitude column by this to get meters (0.3048 for
    # feet-reporting archives like the DISCOVER-AQ P-3B PDS GPS_ALT)
    alt_scale_to_m: float = 1.0
    # Wind pair for vector averaging in the 60 s raw statistics; direction is
    # meteorological (degrees the wind blows FROM, clockwise from north).
    wind_speed_suffix: str = "Wind_Speed"
    wind_dir_suffix: str = "Wind_Direction"
    # Wavelengths (nm) fed to ISARA; keys above must cover these
    dry_wvl_sca: list = field(default_factory=lambda: [450, 550, 700])
    dry_wvl_abs: list = field(default_factory=lambda: [470, 532, 660])
    wet_wvl_sca: list = field(default_factory=lambda: [550])
    val_wvl: list = field(default_factory=list)  # extra output wavelengths


@dataclass
class FilterConfig:
    """Row-level (1 Hz) QC thresholds, after Kacenelenbogen et al. (2022) A1.1."""

    cloud_n_max_cm3: float = 1.0  # CDP/FCDP droplet number above this = cloud
    cloud_lwc_max_gm3: float = 1.0e-3  # LWC above this = cloud
    use_fcdp: bool = True
    # The thresholds above are in the CDP's ICARTT units (#/cm3, g/m3). The
    # FCDP files report N_FCDP in #/m^3 and LWC_FCDP in kg/m^3; its values are
    # multiplied by these factors before the same thresholds are applied.
    fcdp_n_scale_to_cm3: float = 1.0e-6
    fcdp_lwc_scale_to_gm3: float = 1.0e3
    cloud_pad_s: int = 5  # dilate cloud mask +/- this many seconds
    require_inlet_flag_zero: bool = True  # keep only isokinetic-inlet samples
    min_dry_sc450_Mm: float = 10.0  # drop rows with dry Sc450 <= this (Mm-1)
    min_ssa: float = 0.7  # drop rows with SSA <= this
    ssa_filter_wvl: str = "550"  # which SSA channel the min_ssa test uses
    # gamma-correct Sc to this RH when RH_Sc exceeds it; 100 = never, for
    # sizers that sample at the nephelometer's own RH (PACE-PAX), where an
    # adjusted scattering would no longer match the size distribution
    dry_ref_rh: float = 40.0
    wet_rh: float = 80.0  # RH of the synthesized humidified scattering
    # Ambient-state RH ceiling: rows with RHw above this get NaN ambient values
    # (no capping). 96% matches the effective ceiling of LARGE's own ambient
    # products (empirically recovered from Sc550_submicron_amb); gamma and
    # kappa-Kohler both extrapolate poorly approaching 100% RH.
    ambient_rh_max: float = 96.0


@dataclass
class WindowConfig:
    window_s: int = 60
    min_valid_points: int = 20  # 1 Hz rows required per window
    ae_max_relstd: float = 0.30  # reject window if std(AE)/|mean(AE)| exceeds
    ae_std_mode: str = "relative"  # "relative" or "absolute"
    min_valid_points_per_bin: int = 10  # PSD bin -> NaN if fewer valid samples
    min_ambient_points: int = 10  # ambient-RH samples required per window


@dataclass
class PSDConfig:
    # "" = no mobility sizer on board: the PSD grid is the optical sizer's
    # bins alone (PACE-PAX Twin Otter) and no overlap ratio exists.
    smps_bins_csv: str = str(_PACKAGE_DATA / "ACTIVATE_SMPS_bins.csv")
    las_bins_csv: str = str(_PACKAGE_DATA / "ACTIVATE_LAS_bins.csv")
    variant_name: str = "submicron"  # label recorded in output
    # Hard cap on the PSD grid (bin centers kept while dpg <= psd_max_um).
    # Since V6 the submicron variant is realized by the impactor PENETRATION
    # weighting below, not by this cap: a D50 impactor transmits ~50% of
    # particles AT its cut size and rolls off gradually, so any sharp
    # truncation misrepresents the sampled PSD (V5 sharp cuts at 0.75 or
    # 1.0 um both under-predicted red scattering). Keep this cap safely
    # above where the penetration reaches ~0 (2.0 um for submicron); set it
    # to inlet_cutoff_um for the total variant.
    psd_max_um: float = 2.0
    # LARGE nephelometer impactor model (submicron variant; Schlosser et al.
    # 2025 gives D50 = 1.0 um AERODYNAMIC). Retrieval-side only: the PSD fed
    # to ISARA is multiplied by the log-logistic penetration
    #   P(D_a) = 1 / (1 + (D_a/D50)^s),  s = ln(5.25)/ln(impactor_gsd),
    # with D_a = dpg * sqrt(impactor_rho_gcm3) (spheres; AmmSO4 density
    # consistent with the LAS sizing). impactor_gsd is the 16-84% steepness
    # (P=0.84 at D50/gsd, 0.16 at D50*gsd). The reported windowed PSD stays
    # unweighted. Set impactor_d50_aero_um = 0 to disable (total variant).
    impactor_d50_aero_um: float = 0.0
    impactor_gsd: float = 1.15
    impactor_rho_gcm3: float = 1.77
    impactor_min_penetration: float = 0.005  # drop bins below this P
    # Free-text provenance of the cut parameters when they are not the
    # nominal hardware values (e.g. an effective cut inferred from the data);
    # exported as the root attribute impactor_note.
    impactor_note: str = ""
    # Anchored PSD correction (isara.psd_correction_form = "anchored"):
    # common_factor multiplies every PSD bin; it is set only where
    # references outside the sizers (AMS/PILS volume, CCN with composition
    # kappa) show a loss common to all sizers, with the evidence in
    # common_factor_note. anchor_sigma_ln is the 1-sigma ln uncertainty of
    # the anchored level (C and the SMPS absolute), propagated as a held
    # mode. overlap_band_um is where the SMPS/optical-sizer ratio is taken.
    common_factor: float = 1.0
    common_factor_note: str = ""
    anchor_sigma_ln: float = 0.2
    overlap_band_um: list = field(default_factory=lambda: [0.14, 0.20])
    # Optical-sizer identity of the coarse PSD instrument: column tag (LAS
    # or UHSAS...), its calibration RI, and its laser wavelength. Used by
    # the RI sizing correction (LAS_RI_CORRECTION_PLAN.md); las_bins_csv
    # holds this instrument's bins whatever the tag.
    optical_instrument_tag: str = "LAS"
    optical_cal_ri: float = 1.52     # AmmSO4 1.52; PSL 1.58 (Moore et al. 2021)
    optical_lambda_nm: float = 633.0  # LAS 633; UHSAS 1054
    # Fallback optical sizer: on 1 Hz rows where the primary instrument has
    # no data in any grid bin, the fallback's bins (which must share the
    # primary's nominal bin centers, e.g. LAS backing UHSAS on the LARGE
    # decade grid) fill the same grid slots. Windows dominated by fallback
    # rows use fallback_cal_ri/fallback_lambda_nm for the RI sizing
    # correction and the isara.fallback_* priors. "" disables.
    fallback_instrument_tag: str = ""
    fallback_bins_csv: str = ""
    fallback_cal_ri: float = 1.58
    fallback_lambda_nm: float = 633.0
    # Free-text, campaign-specific caveats on each optical sizer (known
    # closure biases etc.), written into the comment of the windowed
    # psd_optical_sizer flag so users can see why one sizer's windows may
    # deserve less trust. "" = no caveat.
    optical_caveat: str = ""
    fallback_caveat: str = ""
    # Supermicron section of the RETRIEVAL size distribution from an
    # aerodynamic sizer (APS), for campaigns whose optical sizer stops near
    # 1 um while the scattering is measured without a size cut. "" = none.
    # The archived aerodynamic diameters (unit density, spheres) become
    # volume-equivalent ones with one effective density rho_p/chi (particle
    # density over dynamic shape factor): D = D_a / sqrt(rho_p/chi). 1.8 +-
    # 15% spans dry sea salt (2.2/1.08 = 2.0), mineral dust (2.6/1.4 = 1.9)
    # and salt that still holds water at 50% RH (1.55). Bins below the
    # hand-off are dropped. Needs psd_correction_form
    # "anchored": the fitted correction is the optical sizer's and is not
    # applied to these bins; their count and diameter uncertainties enter as
    # two held modes of their own.
    aero_instrument_tag: str = ""
    aero_bins_csv: str = ""          # bin table in AERODYNAMIC um
    # Geometric hand-off diameter: optical-sizer bins that end above it are
    # dropped. 0 = the optical sizer's last edge. Use it when the last
    # optical bins read low (a sizer's top bin often does).
    aero_handoff_um: float = 0.0
    aero_effective_density: float = 1.8     # rho_p/chi [g cm-3]
    aero_density_sigma_ln: float = 0.15
    aero_count_sigma_ln: float = 0.20
    # Coarse sizer for the supermicron-share diagnostic (V8
    # coarse_scattering_fraction; not a retrieval input): column tag (APS,
    # or the optical sizer itself on ACTIVATE), an optional bin table
    # (else diameters are parsed from the column names) and whether its
    # bins are "aerodynamic" (APS) or "optical" diameters. "" disables.
    coarse_instrument_tag: str = ""
    coarse_bins_csv: str = ""
    coarse_diameter: str = "aerodynamic"
    # Hand-off diameter when the SMPS and LAS bin ranges overlap (0 = the
    # instruments must not overlap, the ACTIVATE case). SMPS bins with
    # center <= stitch and LAS bins with center > stitch are kept.
    stitch_dp_um: float = 0.0
    inlet_cutoff_um: float = 5.0  # aircraft inlet 50% cutoff; hard upper limit
    smps_min_dp_um: float = 0.0  # optionally trim smallest SMPS bins


@dataclass
class IsaraConfig:
    # Dry RRI search grid (the IRI grid is fixed inside ISARA). The mean of
    # all grid candidates matching the measurements within tolerance is the
    # reported CRI, so widening this range can shift results everywhere, not
    # only at the old bounds.
    rri_min: float = 1.47
    rri_max: float = 1.56
    rri_step: float = 0.01
    size_equ: str = "cs"
    shape: str = "sphere"
    nonabs_fraction: float = 0.0
    rho_dry: float = 1.0
    rho_wet: float = 1.0
    num_theta: int = 2
    n_workers: int = 8
    use_lut: bool = True  # precomputed-optics CRI search (falls back per window)
    lut_min_pattern_count: int = 5  # build a LUT only for bin patterns this common
    # 'mopsmap' = Fortran subprocess per forward call (historical); 'table' =
    # in-process integration over the mopsmap_sphere_table extract in
    # ISARA_code (~100x faster, spheres only, <=0.21% vs exact Mie). The LUT
    # machinery above is only relevant to the 'mopsmap' engine.
    forward_engine: str = "table"
    # chi^2 sigmas: "instrument-cov" (default) = full observation+model
    # covariance: UM instrument terms plus rank-1 outer products of the
    # correlated structural nuisances (PSD diameter scale, concentration
    # scale, impactor parameters), so residuals along known model-
    # uncertainty directions are marginalized over instead of rejected;
    # "instrument" = diagonal UM sigmas only (V7 behavior; conditional on
    # a perfect model); "legacy" = fixed tolerances (20%/1 Mm-1/1%).
    chi2_sigma: str = "instrument-cov"
    # Per-candidate optical-sizer RI sizing correction (bin remapping via
    # the qsca_partial response kernel). When on, the correlated lnD
    # nuisance shrinks to sizing_residual_lnd (calibration transfer +
    # geometry + convention residuals).
    sizing_correction: bool = False
    sizing_residual_lnd: float = 0.05
    # 1-sigma of the correlated PSD concentration-scale nuisance (fraction
    # of the forward coefficients). Sizer-specific: the LAS campaign
    # configs set 0.20 (the SEAC4RS LAS dry closure of ~0.6 showed 0.10 is
    # optimistic for LAS, though three campaigns cannot pin the true value
    # and SEAC4RS may be a calibration outlier); UHSAS variants keep the
    # 0.10 default. Feeds both the CRI-stage obs_cov and the uncertainty
    # stage's nuisance MAP (psd_scale_factor_fit / *_dry_fit outputs).
    n_scale_sigma: float = 0.10
    # Priors applied to windows whose PSD came from the fallback optical
    # sizer (psd.fallback_instrument_tag); the LAS values by default.
    fallback_sizing_residual_lnd: float = 0.10
    fallback_n_scale_sigma: float = 0.20
    # V8 per-window PSD fit state (V8_CHANGES_SPEC.md Sect. 3). Priors of
    # the fitted modes: ln(concentration scale), counting-efficiency slope
    # on optical-sizer bins above fit_state.SLOPE_D0_UM, IRI spectral slope
    # w (k = IRI_ref (lambda/iri_ref_nm)^-w). n_scale_sigma and the lnD
    # sigmas above stay in use for the starting CRI and the held modes.
    fit_scale_prior_ln: float = 2.0
    fit_slope_prior: float = 5.0
    # PSD correction form (CAMPAIGN_INTAKE.md K3). "anchored" (V9): the PSD
    # at and below the 0.2 um hinge is fixed at the archived PSD x
    # psd.common_factor, with the optical-sizer bins first scaled by the
    # flight-median SMPS/OPC overlap ratio; above the hinge the optical bins
    # get exp(s x + c x^2), x = ln(D/0.2 um), with s and c fitted per window.
    # "scale_slope" (V8): one fitted scale on all bins plus the hinged slope.
    psd_correction_form: str = "anchored"
    fit_curvature_prior: float = 2.0
    iri_slope_prior: float = 1.0
    iri_ref_nm: float = 532.0
    # 15, not the spec's 6: the RRI secant needs 5-7 passes from far starts
    # and up to ~12 from the grid centre (windows V7 could not retrieve)
    fit_max_iter: int = 15
    # nephelometer f_rel regime for sigma_scattering; "" = auto: "pm1" when
    # an impactor is configured (submicron variant), else "pm10".
    neph_regime: str = ""
    # 'chi2-wmean' = Gaussian-posterior weighted mean over the CRI and kappa
    # grids (sigma = the historical tolerances; gate min reduced chi^2 <= 1):
    # best RMSE, ~+30% more successful retrievals, continuous weights (see
    # scripts/estimator_study.py). 'linf-mean' = historical ISARA selection
    # (all channels inside tolerance / first-kappa-within-1%).
    estimator: str = "chi2-wmean"
    # Kappa fit objective. 'ratio' (default) fits the forward-modeled
    # scattering ENHANCEMENT (wet/dry at the retrieved CRI) to the
    # synthesized-wet/measured-dry target, so PSD amplitude errors (sizer
    # under/overcounting) cancel out of kappa. 'absolute' = pre-V3 behavior,
    # fitting the wet coefficient directly: with the CRI bounded by its
    # grid, kappa was the only remaining amplitude degree of freedom and
    # absorbed the full dry-closure error (SEAC4RS 2026-09: LAS closure
    # ~0.61 inflated kappa to ~0.30; UHSAS closure ~1.06 gave ~0.05).
    # 'ratio' is also the framing the wet_sigma budget and the uncertainty
    # module already assume (calibration/PSD nuisances cancel in the ratio).
    kappa_objective: str = "ratio"
    # Lower edge of the kappa search grid (upper edge 1.4, step 0.001).
    # Slightly negative (default -0.10) so windows whose synthesized
    # wet/dry enhancement target is < 1 (gamma noise around f~1; common in
    # thick smoke) retrieve an honest near-zero/negative EFFECTIVE kappa
    # instead of hard-failing, and so the chi2-wmean posterior is not
    # truncated at 0 (truncation biases near-zero kappa high). Negative
    # kappa is statistical, not literal water loss: humidified-state
    # products (wet/ambient PSDs, CRI, growth factors) are only computed
    # for kappa >= 0, and ISARA excludes grid candidates whose gf^3 would
    # fall below 0.3 at the fit RH (complex/divergent growth). At the 80%
    # fit RH, kappa = -0.1 gives gf^3 = 0.6 -- safely real.
    kappa_min: float = -0.10
    # RH of the measured dry state in the kappa-Kohler growth (V10).
    # "nephelometer": the dry state (sizer PSD, dry scattering, retrieved
    # CRI) sits at the window-mean nephelometer RH capped at
    # filters.dry_ref_rh (windowed rh_dry_reference; the assumed constant
    # where the campaign archives no nephelometer RH). The kappa fit and
    # the wet and ambient states count their growth from that state,
    # gf^3 = (1 + kappa a(RH)) / (1 + kappa a(RH_dry)), a = RH/(100-RH), so
    # kappa is referenced to 0% RH as kappa-Kohler defines it.
    # "zero": the measured dry state is taken as free of water (V9 and
    # earlier). The same wet/dry target then gives a smaller kappa (7-28%
    # by campaign in V9) and an ambient state that is grown even where the
    # ambient RH is at or below the nephelometer RH.
    kappa_dry_reference: str = "nephelometer"
    # False: no kappa and no humidified or ambient products, for a campaign
    # whose humidified scattering (gamma) cannot be trusted. gamma is then
    # used nowhere: the wet and ambient scattering targets are missing, so
    # the kappa step is not attempted, and the dry scattering is taken as
    # sampled instead of being adjusted to filters.dry_ref_rh. The archived
    # gamma stays under /observations. kappa_note states the reason and is
    # exported (root attribute and the comment of kappa).
    retrieve_kappa: bool = True
    kappa_note: str = ""


@dataclass
class MergeConfig:
    """Drives the campaign-agnostic ICARTT->pickle merge stage (ASCENT_ACP.merge).

    Generalizes the formerly ACTIVATE-hardcoded wrapper; the merge engine
    (icartt_read_and_merge.icartt_merger) is called unchanged.
    """

    icartt_dir: str = ""            # directory of source .ict files
    instruments: list = field(default_factory=list)  # instrument tokens to include
    # Regex matching the source filenames; must expose named groups 'instr'
    # (validated against `instruments`) and 'date' (parsed with `date_format`).
    filename_regex: str = r"^(?P<instr>[A-Za-z0-9\-]+)_HU25_(?P<date>\d{8})_R\d+(_L\d)?\.ict$"
    date_format: str = "%Y%m%d"
    merge_mode: str = "Merge_Beside"
    master_timeline_step_s: int = 1  # grid spacing (s) of the per-date timeline
    prefix_instr_name: bool = True
    exclude_regexes: list = field(default_factory=list)  # columns to drop post-merge
    n_workers: int = 6
    staging_dir: str = ""           # "" -> /tmp/<campaign>_merge_staging
    # Instrument token whose ICARTT files define the flight envelopes (their
    # first/last data times become takeoff/landing; _L1/_L2 files are separate
    # flights). "" -> fall back to data-presence gap detection on the frame.
    flight_marker_instrument: str = ""
    # Values to drop by a companion flag column, applied after the merge.
    # Entries: {"value_regex", "flag_regex", "keep": [accepted flag values],
    # "reason"} (regexes searched in the merged column names). Example:
    # SEAC4RS DACOM CO is gap-filled from another analyzer where
    # CO_Flag_DACOM = 1.
    flag_masks: list = field(default_factory=list)
    # Physical-range masks applied after the merge, for instruments whose
    # declared missing value or LLOD/ULOD flags the merge engine does not
    # remove (ISSUES.md). Entries: {"column_regex", "min", "max" (either
    # optional), "reason"}; values outside the range become missing.
    valid_ranges: list = field(default_factory=list)
    # Columns set to missing on whole flights, for archive files that hold
    # the wrong data. Entries: {"column_regex", "dates": [takeoff days,
    # "YYYY-MM-DD"], "reason"}. Example: the FIREX-AQ files of the unheated
    # LAS hold the heated LAS's bins on four flights.
    date_masks: list = field(default_factory=list)
    # Measurement-basis overrides for source files whose ICARTT header is
    # known to state the wrong STP/ambient basis. Each entry:
    # {"instrument_regex": <regex on the filename instrument token>,
    #  "basis": "STP" | "ambient", "reason": <evidence, cited in the output>}.
    # The source files are never modified; the override changes only how
    # the pipeline labels and (from V9) converts those columns. Optional
    # "column_regex" (searched in the variable name) limits an entry to some
    # columns of the instrument. "basis": "unspecified" acknowledges a column
    # whose basis is not known: it passes through as archived, labelled so.
    basis_overrides: list = field(default_factory=list)


@dataclass
class BasisConfig:
    """V9 measurement basis (ASCENT_ACP.basis, V9_AMBIENT_BASIS_PLAN.md)."""

    # "ambient": every STP-labelled per-volume column of the merged frame is
    # converted to ambient T, P before windowing, x_amb = x_STP (P/P_ref)(T_ref/T).
    # "native": no conversion (V8 behavior; values stay as archived).
    target: str = "ambient"
    # Static pressure (hPa) and temperature (degC) column suffixes; "" falls
    # back to channels.rh_ambient_press_hpa_suffix / rh_ambient_temp_c_suffix.
    press_hpa_suffix: str = ""
    temp_c_suffix: str = ""
    # P or T gaps up to this many seconds are interpolated linearly; rows in
    # longer gaps get fill in the converted columns (row-QC bit missing_static_pt).
    max_gap_s: int = 10
    # Standard state of instruments whose header says STP without numbers.
    # Entries: {"instrument_regex", "T_ref_K", "P_ref_hPa", "note"}; the note
    # must say where the numbers come from. A config entry wins over the header.
    stp_references: list = field(default_factory=list)
    # Factor columns the archive ships itself, used only on rows where the
    # static P or T is missing (a flight without a housekeeping file).
    # Entries: {"variable": <header variable name>, "relation": "inverse" |
    # "direct", "note"}; "inverse" means x_ambient = x_STP / value (LARGE
    # stdPT), "direct" x_ambient = x_STP * value.
    archived_factor_variables: list = field(default_factory=list)
    # Absolute noise floors of the nephelometer and PSAP error models in the
    # converted basis. "scaled": multiplied by the window-mean factor, so every
    # sigma is the archived-basis sigma x F and the fit weights are unchanged
    # by the conversion. "instrument": applied unscaled, i.e. read as floors
    # at instrument (near-ambient) conditions.
    noise_floor: str = "scaled"


@dataclass
class OutputConfig:
    """Controls the grouped netCDF export (ASCENT_ACP.netcdf_export)."""

    version: str = "V10"            # filename version tag
    emit_observations: bool = True  # /observations native-cadence passthrough
    float32: bool = True            # store float vars as float32
    compression_level: int = 4      # zlib complevel (0 = off)


@dataclass
class PolaraConfig:
    """POLARA, the polar-nephelometer phase-matrix retrieval (polara/),
    exported as /windowed/retrievals/polara (ASCENT_ACP.polara)."""

    # Per-cycle result file written by ``python -m polara.export``; "" = the
    # campaign has no POLARA product and the group is not written.
    cycles_nc: str = ""
    # Name of the POLARA run (its directory under polara/output/) that the
    # ``polara`` stage of ASCENT_ACP.run builds cycles_nc from; "" = no such
    # stage, cycles_nc is used as it is.
    run_name: str = ""
    workers: int = 7                # processes of that build
    # Polar nephelometer behind the file: "PI-Neph" or "LiNeph". Selects the
    # texts of the group (ASCENT_ACP.polara.INSTRUMENTS).
    instrument: str = "PI-Neph"
    # Standard state of the extensive values in that file (default: PI-Neph
    # reduction, inephConstants.m; the LiNeph files are at 1013.25 hPa). They are converted to ambient T, P at export when
    # basis.target = "ambient".
    T_ref_K: float = 273.15
    P_ref_hPa: float = 1000.0


@dataclass
class PipelineConfig:
    campaign: str = "ACTIVATE"
    year: str = ""
    paths: PathsConfig = field(default_factory=PathsConfig)
    channels: ChannelConfig = field(default_factory=ChannelConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    psd: PSDConfig = field(default_factory=PSDConfig)
    isara: IsaraConfig = field(default_factory=IsaraConfig)
    merge: MergeConfig = field(default_factory=MergeConfig)
    basis: BasisConfig = field(default_factory=BasisConfig)
    polara: PolaraConfig = field(default_factory=PolaraConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_json(self, path=None):
        txt = json.dumps(dataclasses.asdict(self), indent=2)
        if path is not None:
            Path(path).write_text(txt)
        return txt

    @classmethod
    def from_json(cls, path):
        raw = json.loads(Path(path).read_text())
        return cls._from_dict(raw)

    @classmethod
    def _from_dict(cls, raw):
        kwargs = {}
        for f in dataclasses.fields(cls):
            if f.name not in raw:
                continue
            val = raw[f.name]
            sub = {
                "paths": PathsConfig,
                "channels": ChannelConfig,
                "filters": FilterConfig,
                "window": WindowConfig,
                "psd": PSDConfig,
                "isara": IsaraConfig,
                "merge": MergeConfig,
                "basis": BasisConfig,
                "polara": PolaraConfig,
                "output": OutputConfig,
            }.get(f.name)
            kwargs[f.name] = sub(**val) if sub else val
        unknown = set(raw) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**kwargs)
