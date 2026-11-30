import pytest

from bl03u_masstool.core.normalization import extract_acquisition_time_s


@pytest.mark.parametrize("value", ["2024-11-09 14:30:05", "14:30:05", "2 s (estimated)", "1/2", "0 s"])
@pytest.mark.parametrize("separator", [":", "="])
def test_acquisition_time_rejects_non_duration_headers(value, separator):
    assert extract_acquisition_time_s([f"Time{separator} {value}"], fallback=10) is None


@pytest.mark.parametrize("value, seconds", [
    ("1.5", 1.5), ("2e2 ms", 0.2), ("1.5 min", 90), ("2s", 2), ("3 SEC", 3), ("4 seconds", 4),
])
def test_acquisition_time_accepts_full_scalar_and_unit(value, seconds):
    assert extract_acquisition_time_s([f"Acquisition Time: {value}"]) == pytest.approx(seconds)
