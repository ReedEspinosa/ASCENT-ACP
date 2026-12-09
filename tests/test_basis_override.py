"""Measurement-basis labels: header parsing (incl. OTHER_COMMENTS) and config overrides."""
from ASCENT_ACP import icartt_headers as ih
from ASCENT_ACP.netcdf_export import ColumnMeta


def _hdr(token, title, data_info="", other="", var="Sc550_total", units="Mm-1"):
    h = ih.Header(path=f"/x/{token}_P3B_20140717_R0.ict", token=token, title=title,
                  title_clean=title.replace(" ", "_"), data_info=data_info, other_comments=other)
    h.variables = [ih.VarInfo(name=var, units=units, standard="", description="")]
    return h


def test_other_comments_basis_is_read():
    h = _hdr("DISCOVERAQ-LARGE-SP2", "SP2 data", data_info="Units: mBC,ng m-3",
             other="data are reported at standard pressure and temperature (1013 hPa and 273.15 K)",
             var="mBC", units="ng m-3")
    cm = ColumnMeta({"a": h}, {})
    assert cm.attrs("SP2_data_mBC", "SP2_data", "aerosol_composition")["measurement_conditions"] == "STP"


def test_override_relabels_and_records_header_basis():
    h = _hdr("DISCOVERAQ-LARGE-OPTICAL", "optical data",
             data_info="Aerosol measurements are reported at standard temperature and pressure (0 deg C, 1013 mb)")
    plain = ColumnMeta({"a": h}, {})
    assert plain.basis_of("optical_data_Sc550_total") == "STP"
    ov = ColumnMeta({"a": h}, {}, [{"instrument_regex": "LARGE-OPTICAL", "basis": "ambient", "reason": "test"}])
    a = ov.attrs("optical_data_Sc550_total", "optical_data", "optical")
    assert a["measurement_conditions"] == "ambient"
    assert a["measurement_conditions_header"] == "STP" and "test" in a["measurement_conditions_note"]
    assert ov.basis_of("optical_data_Sc550_total") == "ambient"


def test_override_leaves_other_instruments_alone():
    h = _hdr("DISCOVERAQ-LARGE-UHSAS", "uhsas data",
             data_info="Aerosol measurements are reported at ambient temperature and pressure",
             var="dNdlogD_01", units="cm-3")
    ov = ColumnMeta({"a": h}, {}, [{"instrument_regex": "LARGE-OPTICAL", "basis": "ambient", "reason": "x"}])
    a = ov.attrs("uhsas_data_dNdlogD_01", "uhsas_data", "microphysical")
    assert a["measurement_conditions"] == "ambient" and "measurement_conditions_note" not in a
