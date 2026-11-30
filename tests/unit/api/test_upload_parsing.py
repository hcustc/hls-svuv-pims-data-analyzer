
import pytest

from bl03u_masstool.core.pie_analysis import (
    build_pie_curves,
)


def test_api_parses_uploaded_pie_curve_tables():

    pytest.importorskip("fastapi")
    from bl03u_masstool.api.app import _parse_uploaded_pie_curves

    long_table = b"mz,energy,intensity\n15,11.0,1.2\n15,11.5,2.4\n29,11.0,0.4\n"
    long_df = _parse_uploaded_pie_curves(long_table, "curve.csv")
    long_curves = build_pie_curves(long_df)
    assert sorted(long_curves) == [15, 29]
    assert long_curves[15]["intensities"] == [1.2, 2.4]

    wide_table = b"energy,15,29\n11.0,1.0,0.2\n11.5,2.0,0.5\n"
    wide_df = _parse_uploaded_pie_curves(wide_table, "curve.csv")
    wide_curves = build_pie_curves(wide_df)
    assert sorted(wide_curves) == [15, 29]
    assert wide_curves[29]["energies"] == [11.0, 11.5]
