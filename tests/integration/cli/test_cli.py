from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CLI_MODULE = "bl03u_masstool.scripts.bl03u_cli"


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    src_root = str(PROJECT_ROOT / "src")
    env["PYTHONPATH"] = src_root + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else src_root
    return env


def _write_spectrum(path: Path, *, energy: float, temperature: float, io: float, scale: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    y = [0.0] * 50
    y[21] = 1.0 * scale
    y[22] = 10.0 * scale
    y[23] = 1.0 * scale
    header = [
        f"Energy:{energy} eV",
        f"IO:{io} nA",
        "Beam Current:1mA",
        "Undulator Offset:0mm",
        "Time:1 s",
        "Burner Position:0 mm",
        f"Temperature:{temperature} C",
        "DIFF PRESSURE:1Pa",
        "ION PRESSURE:1Pa",
        "TOF PRESSURE:1Pa",
    ]
    path.write_text("\n".join(header + [str(value) for value in y]), encoding="utf-8")


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", CLI_MODULE, *args],
        cwd=PROJECT_ROOT,
        env=_cli_env(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )


def _run_cli_allow_failure(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", CLI_MODULE, *args],
        cwd=PROJECT_ROOT,
        env=_cli_env(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def test_cli_formula_outputs_json():
    result = _run_cli("formula", "Ca(OH)2")
    payload = json.loads(result.stdout)

    assert payload["composition"] == {"Ca": 1, "O": 2, "H": 2}
    assert payload["nominal_mass"] == 74


@pytest.mark.parametrize("method_options", [[], ["--integration-method", "gaussian"]])
def test_cli_pie_writes_csv_and_curve_json(tmp_path, method_options):
    _write_spectrum(tmp_path / "11.0eV" / "spectrum.txt", energy=11.0, temperature=300, io=10, scale=1)
    _write_spectrum(tmp_path / "12.0eV" / "spectrum.txt", energy=12.0, temperature=300, io=10, scale=2)
    peaks = tmp_path / "peaks.csv"
    peaks.write_text("mz,peak,start,end\n22,22,21,23\n", encoding="utf-8")
    output = tmp_path / "pie.csv"
    curves_json = tmp_path / "pie_curves.json"
    manifest_json = tmp_path / "pie_manifest.json"
    evidence_json = tmp_path / "pie_evidence.json"
    report_md = tmp_path / "pie_report.md"

    _run_cli(
        "pie",
        str(tmp_path),
        "--manual-peak-path",
        str(peaks),
        *method_options,
        "--no-gaussian",
        "--photon-mode",
        "off",
        "--output",
        str(output),
        "--curves-json",
        str(curves_json),
        "--manifest-json",
        str(manifest_json),
        "--evidence-json",
        str(evidence_json),
        "--report-md",
        str(report_md),
    )

    df = pd.read_csv(output)
    curves = json.loads(curves_json.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    evidence = json.loads(evidence_json.read_text(encoding="utf-8"))
    report = report_md.read_text(encoding="utf-8")
    assert df["energy"].tolist() == [11.0, 12.0]
    curve_key = next(iter(curves))
    assert float(curve_key) == pytest.approx(22.0)
    assert curves[curve_key]["mz"] == pytest.approx(22.0)
    assert curves[curve_key]["mz_rounded"] == 22
    assert curves[curve_key]["intensities"] == [12.0, 24.0]
    assert manifest["parameters"]["integration_method"] == "sum_counts"
    assert set(df["integration_method"]) == {"sum_counts"}
    assert manifest["analysis_type"] == "pie"
    assert manifest["data_summary"]["curve_count"] == 1
    assert evidence[curve_key]["confidence_level"] == "unfitted"
    assert "m/z 级证据摘要" in report


def test_cli_pie_fit_pics_requires_database(tmp_path):
    result = _run_cli_allow_failure("pie", str(tmp_path), "--fit-pics")
    assert result.returncode == 2
    assert "error: --fit-pics requires --database" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("method_options", [[], ["--integration-method", "gaussian"]])
def test_cli_temperature_writes_csv_and_curve_json(tmp_path, method_options):
    _write_spectrum(tmp_path / "400.txt", energy=12.0, temperature=400, io=10, scale=1)
    _write_spectrum(tmp_path / "500.txt", energy=12.0, temperature=500, io=10, scale=2)
    peaks = tmp_path / "peaks.csv"
    peaks.write_text("mz,peak,start,end\n22,22,21,23\n", encoding="utf-8")
    output = tmp_path / "temperature.csv"
    curves_json = tmp_path / "temperature_curves.json"
    manifest_json = tmp_path / "temperature_manifest.json"
    evidence_json = tmp_path / "temperature_evidence.json"
    report_md = tmp_path / "temperature_report.md"

    _run_cli(
        "temperature",
        str(tmp_path),
        "--manual-peak-path",
        str(peaks),
        *method_options,
        "--no-gaussian",
        "--no-photon-normalize",
        "--output",
        str(output),
        "--curves-json",
        str(curves_json),
        "--manifest-json",
        str(manifest_json),
        "--evidence-json",
        str(evidence_json),
        "--report-md",
        str(report_md),
    )

    df = pd.read_csv(output)
    curves = json.loads(curves_json.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    evidence = json.loads(evidence_json.read_text(encoding="utf-8"))
    report = report_md.read_text(encoding="utf-8")
    assert df["temperature"].tolist() == [400.0, 500.0]
    curve_key = next(iter(curves))
    assert float(curve_key) == pytest.approx(22.0)
    assert curves[curve_key]["mz"] == pytest.approx(22.0)
    assert curves[curve_key]["mz_rounded"] == 22
    assert curves[curve_key]["areas"] == [12.0, 24.0]
    assert manifest["parameters"]["integration_method"] == "sum_counts"
    assert set(df["integration_method"]) == {"sum_counts"}
    assert manifest["analysis_type"] == "temperature"
    assert evidence[curve_key]["curve"]["point_count"] == 2
    assert "有效温度点少于 3 个" in report


@pytest.mark.parametrize("missing_field", ["Temperature", "Energy", "IO", "Beam Current"])
def test_cli_temperature_rejects_missing_metadata_without_writing_artifacts(tmp_path, missing_field):
    scan = tmp_path / "scan"
    _write_spectrum(scan / "valid.txt", energy=12, temperature=400, io=10, scale=1)
    invalid = scan / "invalid.txt"
    _write_spectrum(invalid, energy=12, temperature=500, io=10, scale=2)
    lines = invalid.read_text(encoding="utf-8").splitlines()
    invalid.write_text("\n".join(
        "Metadata" if line.startswith(f"{missing_field}:") else line for line in lines
    ), encoding="utf-8")
    peaks = tmp_path / "peaks.csv"
    peaks.write_text("mz,peak,start,end\n22,22,21,23\n", encoding="utf-8")
    outputs = [tmp_path / name for name in (
        "result.csv", "curves.json", "manifest.json", "evidence.json", "report.md",
    )]
    result = _run_cli_allow_failure(
        "temperature", str(scan), "--manual-peak-path", str(peaks),
        "--light-source", "beam_current" if missing_field == "Beam Current" else "io",
        "--output", str(outputs[0]), "--curves-json", str(outputs[1]),
        "--manifest-json", str(outputs[2]), "--evidence-json", str(outputs[3]),
        "--report-md", str(outputs[4]),
    )

    assert result.returncode == 2
    assert "invalid.txt" in result.stderr
    assert missing_field.lower() in result.stderr.lower()
    assert "Traceback" not in result.stderr
    assert not any(output.exists() for output in outputs)


def test_cli_temperature_rejects_zero_kr_without_exporting_results(tmp_path):
    scan = tmp_path / "scan"
    for temperature, kr in ((400, 10), (500, 0)):
        path = scan / f"{temperature}.txt"
        _write_spectrum(path, energy=12, temperature=temperature, io=1, scale=1)
        lines = path.read_text(encoding="utf-8").splitlines() + ["0.0"] * 50
        lines[10 + 84] = str(kr)
        path.write_text("\n".join(lines), encoding="utf-8")
    peaks = tmp_path / "peaks.csv"
    peaks.write_text("mz,peak,start,end\n22,22,21,23\n84,84,83,85\n", encoding="utf-8")
    output_dir = tmp_path / "exports"
    result = _run_cli_allow_failure(
        "temperature", str(scan), "--manual-peak-path", str(peaks),
        "--integration-method", "sum_counts", "--kr-correct",
        "--output", str(output_dir / "result.csv"),
        "--curves-json", str(output_dir / "curves.json"),
        "--manifest-json", str(output_dir / "manifest.json"),
        "--evidence-json", str(output_dir / "evidence.json"),
        "--report-md", str(output_dir / "report.md"),
    )

    assert result.returncode == 2
    assert "500" in result.stderr and "84" in result.stderr
    assert "Traceback" not in result.stderr
    assert not output_dir.exists()


def test_cli_relative_output_uses_user_data_directory(tmp_path, monkeypatch):
    from bl03u_masstool.core import runtime_paths
    from bl03u_masstool.scripts import bl03u_cli

    bundled = tmp_path / "bundle"
    user_data = tmp_path / "user"
    monkeypatch.setattr(runtime_paths, "REPO_ROOT", bundled)
    monkeypatch.setenv("BL03U_USER_DATA_DIR", str(user_data))
    relative = "output/formula.json"
    assert bl03u_cli.main(["formula", "CO2", "--output", relative]) == 0
    assert json.loads((user_data / relative).read_text())["formula"] == "CO2"
    assert not (bundled / relative).exists()
