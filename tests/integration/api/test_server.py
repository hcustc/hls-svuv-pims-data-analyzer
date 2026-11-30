from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bl03u_masstool.api import app as server
from bl03u_masstool.api import jobs
from bl03u_masstool.core.config import PeakDetectionConfig
from bl03u_masstool.core.spectrum_io import Spectrum

PICS_UPLOAD = (
    b"mz,name,energy_ev,cross_section,ionization_energy\n"
    b"18,Water,11.0,0.1,12.6\n"
    b"18,Water,12.0,0.2,12.6\n"
)


def _client() -> TestClient:
    return TestClient(server.app)


def _write_test_pics_db(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.executescript(server.SCHEMA_SQL)
        conn.execute(
            "INSERT INTO species (id, mz, name, ionization_energy) VALUES (?, ?, ?, ?)",
            (1, 18, "Water", 12.6),
        )
        conn.executemany(
            "INSERT INTO pic_cross_sections (species_id, energy_ev, cross_section) VALUES (?, ?, ?)",
            [(1, 11.0, 0.1), (1, 12.0, 0.2)],
        )
        conn.commit()
    return path


def test_web_root_redirects_to_static_index():
    response = _client().get("/", follow_redirects=False)

    assert response.status_code == 307
    assert response.headers["location"] == "/static/index.html"

    static_response = _client().get("/static/index.html")
    assert static_response.status_code == 200
    assert "HSL SVUV-PIMS Data Analyzer" in static_response.text


@pytest.mark.parametrize(("origin", "allowed"), [
    ("http://localhost", True), ("https://127.0.0.1:8443", True),
    ("https://example.org", False), ("http://localhost.example.org", False),
    ("null", False),
])
def test_cors_allows_only_loopback_origins(origin, allowed):
    client = _client()
    headers = {"Origin": origin}
    response = client.get("/openapi.json", headers=headers)
    assert response.headers.get("access-control-allow-origin") == (origin if allowed else None)
    response = client.options("/spectrum/read", headers={**headers, "Access-Control-Request-Method": "POST"})
    assert response.status_code == (200 if allowed else 400)


def test_api_rejects_database_path_outside_allowed_roots(tmp_path, monkeypatch):
    monkeypatch.delenv("BL03U_ALLOWED_DATA_ROOTS", raising=False)
    outside_database = tmp_path / "outside.sqlite"

    response = _client().get("/api/pics/search", params={"database": str(outside_database)})

    assert response.status_code == 400
    assert "allowed" in response.json()["detail"].lower() or "允许" in response.json()["detail"]


def test_api_allows_configured_data_root_for_database(tmp_path, monkeypatch):
    monkeypatch.setenv("BL03U_ALLOWED_DATA_ROOTS", str(tmp_path))
    database = _write_test_pics_db(tmp_path / "species.sqlite")

    response = _client().get("/api/pics/search", params={"database": str(database), "mz": 18})

    assert response.status_code == 200
    rows = response.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["name"] == "Water"


def test_sum_folder_rejects_outside_allowed_root(tmp_path, monkeypatch):
    monkeypatch.delenv("BL03U_ALLOWED_DATA_ROOTS", raising=False)

    response = _client().get("/spectrum/sum", params={"folder": str(tmp_path)})

    assert response.status_code == 400
    assert "允许" in response.json()["detail"]


def test_sum_folder_reports_missing_and_non_directory_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("BL03U_ALLOWED_DATA_ROOTS", str(tmp_path))
    path = tmp_path / "spectra"
    client = _client()
    assert client.get("/spectrum/sum", params={"folder": str(path)}).status_code == 404
    path.touch()
    assert client.get("/spectrum/sum", params={"folder": str(path)}).status_code == 400


def test_upload_size_limit_precedes_spectrum_temp_file_and_pie_parsing(tmp_path, monkeypatch):
    monkeypatch.setenv("BL03U_ALLOWED_DATA_ROOTS", str(tmp_path))
    database = _write_test_pics_db(tmp_path / "species.sqlite")
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 4)
    monkeypatch.setattr(server.tempfile, "NamedTemporaryFile", lambda **kw: pytest.fail("created temporary file"))
    monkeypatch.setattr(server, "_parse_uploaded_pie_curves", lambda *args: pytest.fail("parsed oversized upload"))
    client = _client()
    for route in ("/spectrum/read", "/spectrum/peaks", "/api/pie/upload_curve"):
        response = client.post(route, content=b"12345", params={"database": str(database)})
        assert response.status_code == 413, route


@pytest.mark.parametrize("route", ["/spectrum/read", "/spectrum/peaks"])
def test_spectrum_decode_errors_are_bad_requests(route, tmp_path, monkeypatch):
    monkeypatch.setattr(server.tempfile, "tempdir", str(tmp_path))
    assert _client().post(route, content=b"\xff").status_code == 400
    assert list(tmp_path.iterdir()) == []


def test_isotope_rejects_invalid_formula():
    assert _client().post("/isotope", json={"formula": "(H2O"}).status_code == 400


def test_invalid_peak_detection_parameters_return_bad_request(monkeypatch):
    def reject_parameters(*args, **kwargs):
        raise ValueError("invalid peak detection parameters")

    monkeypatch.setattr(server, "detect_peaks_by_algorithm", reject_parameters)
    response = _client().post("/spectrum/peaks", content=b"1\n2\n")
    assert response.status_code == 400
    assert response.json()["detail"] == "invalid peak detection parameters"


@pytest.mark.parametrize(
    "filename, suffix",
    [("spectrum.ASC", ".asc"), ("spectrum.unknown", ".txt"), ("spectrum", ".txt")],
)
def test_spectrum_upload_temp_file_is_removed(monkeypatch, filename, suffix):
    paths: list[Path] = []

    def fake_read_bl03u_txt(path, *, trim_start):
        assert trim_start == 0
        temp_path = Path(path)
        assert temp_path.exists()
        paths.append(temp_path)
        return Spectrum(
            x=np.array([1.0, 2.0]),
            y=np.array([3.0, 4.0]),
            metadata_lines=[],
            path=str(temp_path),
        )

    monkeypatch.setattr(server, "read_bl03u_txt", fake_read_bl03u_txt)

    response = _client().post("/spectrum/read", params={"filename": filename}, content=b"1\n2\n")

    assert response.status_code == 200
    assert paths
    assert paths[0].suffix == suffix
    assert not paths[0].exists()


def test_uploaded_peak_windows_index_the_full_read_spectrum():
    client = _client()
    x = np.arange(4300)
    counts = np.rint(60 * np.exp(-0.5 * ((x - 4175) / 3) ** 2))
    body = ("header\n" * 10 + "\n".join(map(str, counts))).encode()
    read = client.post("/spectrum/read", content=body)
    peaks = client.post("/spectrum/peaks", params={"a": 0, "b": 1, "c": 0}, content=body)
    assert read.status_code == peaks.status_code == 200
    spectrum = read.json()
    peak, = peaks.json()["peaks"]
    assert len(spectrum["x"]) == len(spectrum["y"]) == len(counts)
    assert peak["left_bound"] <= peak["index"] <= peak["right_bound"] < len(counts)
    assert spectrum["x"][peak["index"]] == pytest.approx(peak["time"])
    assert spectrum["y"][peak["index"]] == peak["intensity"] == 60


@pytest.mark.parametrize("override", [None, "legacy", "prominence", "cwt", "ensemble", "adaptive"])
def test_detect_peaks_endpoint_uses_calibration(monkeypatch, override):
    monkeypatch.setattr(server, "load_peak_detection_config", lambda: PeakDetectionConfig())
    class FakePeak:
        def to_dict(self):
            return {"mz": 18.0}

    def fake_read_bl03u_txt(path, trim_start=4000):
        assert trim_start == 0
        return Spectrum(
            x=np.array([100.0, 101.0]),
            y=np.array([3.0, 8.0]),
            metadata_lines=[],
            path=str(path),
        )

    def fake_detect_peaks_by_algorithm(y, *, calibration, detection_min_idx, time_offset, **kwargs):
        assert calibration.a == 1.0
        assert calibration.b == 2.0
        assert calibration.c == 3.0
        assert kwargs["algorithm"] == "tof_physics"
        assert kwargs["tof_min_snr"] == (5.25 if override else 4.0)
        assert detection_min_idx == (11 if override else 3000)
        assert time_offset == 100.0
        return [FakePeak()]

    monkeypatch.setattr(server, "read_bl03u_txt", fake_read_bl03u_txt)
    monkeypatch.setattr(server, "detect_peaks_by_algorithm", fake_detect_peaks_by_algorithm)

    params = {"filename": "spectrum.txt", "a": 1.0, "b": 2.0, "c": 3.0}
    if override is not None:
        params.update(algorithm=override, tof_min_snr=5.25, detection_min_idx=11, threshold_end=999)
    response = _client().post("/spectrum/peaks", params=params, content=b"1\n2\n")

    assert response.status_code == 200
    assert response.json()["peaks"] == [{"mz": 18.0}]


def test_pics_server_upload_requires_and_accepts_admin_token(tmp_path, monkeypatch):
    monkeypatch.delenv("BL03U_ADMIN_TOKEN", raising=False)
    client = _client()

    rejected = client.post(
        "/api/pics/upload",
        params={"scope": "server", "filename": "pics.csv"},
        content=PICS_UPLOAD,
    )
    assert rejected.status_code == 403

    database = tmp_path / "maintained.sqlite"
    monkeypatch.setenv("BL03U_ADMIN_TOKEN", "secret")
    monkeypatch.setattr(server, "_default_database_path", lambda: database)

    accepted = client.post(
        "/api/pics/upload",
        params={"scope": "server", "filename": "pics.csv"},
        headers={"x-admin-token": "secret"},
        content=PICS_UPLOAD,
    )

    assert accepted.status_code == 200
    assert accepted.json()["scope"] == "server"
    assert database.exists()


def test_pics_session_upload_returns_searchable_library_id():
    response = _client().post(
        "/api/pics/upload",
        params={"scope": "session", "filename": "pics.csv"},
        content=PICS_UPLOAD,
    )

    assert response.status_code == 200
    library_id = response.json()["library_id"]
    try:
        search = _client().get("/api/pics/search", params={"library_id": library_id, "mz": 18})
        assert search.status_code == 200
        assert search.json()["rows"][0]["name"] == "Water"
    finally:
        with server.PICS_LIBRARIES_LOCK:
            library = server.PICS_LIBRARIES.pop(library_id, None)
        if library is not None:
            # Windows may hold a transient OS-level lock on the SQLite file
            # even after sqlite3 closes its handle. Give it a moment, then
            # accept that the temp file may linger (OS will clean it up).
            try:
                Path(library.database_path).unlink(missing_ok=True)
            except PermissionError:
                time.sleep(0.5)
                try:
                    Path(library.database_path).unlink(missing_ok=True)
                except PermissionError:
                    pass  # temp file – OS will remove it eventually


def test_upload_pie_curve_uses_allowed_database_root(tmp_path, monkeypatch):
    monkeypatch.setenv("BL03U_ALLOWED_DATA_ROOTS", str(tmp_path))
    database = _write_test_pics_db(tmp_path / "species.sqlite")
    curve = b"mz,energy,intensity\n18,11.0,1.0\n18,12.0,2.0\n"

    response = _client().post(
        "/api/pie/upload_curve",
        params={"database": str(database), "filename": "curve.csv"},
        content=curve,
    )

    assert response.status_code == 200
    job_id = response.json()["job_id"]
    curve_response = _client().get(f"/api/pie/curve/{job_id}/18")
    assert curve_response.status_code == 200
    assert curve_response.json()["curve"]["energies"] == [11.0, 12.0]

    artifacts_response = _client().get(f"/api/pie/artifacts/{job_id}")
    assert artifacts_response.status_code == 200
    artifacts = artifacts_response.json()
    assert artifacts["manifest"]["analysis_type"] == "pie"
    assert artifacts["summary"]["curve_count"] == 1
    evidence_item = next(iter(artifacts["evidence"].values()))
    assert evidence_item["mz"] == pytest.approx(18.0)
    assert evidence_item["mz_rounded"] == 18
    assert evidence_item["confidence_level"] == "unfitted"
    assert artifacts["manifest"]["input_path"] == "curve.csv"
    assert artifacts["manifest"]["parameters"]["database_scope"] == "custom"
    assert artifacts["manifest"]["parameters"]["database_name"] == "species.sqlite"
    assert "gaussian" not in artifacts["manifest"]["parameters"]
    artifacts_text = json.dumps(artifacts, ensure_ascii=False)
    assert str(database) not in artifacts_text
    assert str(tmp_path) not in artifacts_text

    fit_response = _client().post(f"/api/pie/fit/{job_id}/18")
    assert fit_response.status_code == 200
    fitted_artifacts = _client().get(f"/api/pie/artifacts/{job_id}").json()
    fitted_evidence = next(iter(fitted_artifacts["evidence"].values()))
    assert fitted_evidence["candidate_count"] == 1
    assert fitted_evidence["fit"] is not None


def test_session_library_cap_unlinks_oldest_and_expired_fits_return_404(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "PICS_LIBRARIES", {})
    monkeypatch.setattr(jobs, "PICS_LIBRARY_TTL_SECONDS", 0)
    monkeypatch.setenv("BL03U_MAX_PICS_LIBRARIES", "2")
    monkeypatch.setattr(server.tempfile, "tempdir", str(tmp_path))
    client = _client()

    def upload_library():
        response = client.post("/api/pics/upload", params={"filename": "pics.csv"}, content=PICS_UPLOAD)
        assert response.status_code == 200
        return response.json()["library_id"]

    first = upload_library()
    path = Path(jobs.PICS_LIBRARIES[first].database_path)
    response = client.post(
        "/api/pie/upload_curve",
        params={"library_id": first},
        content=b"mz,energy,intensity\n18,11,1\n18,12,2\n",
    )
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    try:
        second, third = upload_library(), upload_library()
        assert set(jobs.PICS_LIBRARIES) == {second, third}
        assert {p.stem for p in path.parent.glob("*.sqlite")} == {second, third}
        assert client.get("/api/pics/search", params={"library_id": first}).status_code == 404
        for payload in ({}, {"species_ids": [1]}):
            response = client.post(f"/api/pie/fit/{job_id}/18", json=payload)
            assert response.status_code == 404
            assert response.json()["detail"] == "SQLite PICS截面数据库不存在"
            assert not path.exists()

        # Age eviction still applies below the count limit.
        monkeypatch.setattr(jobs, "PICS_LIBRARY_TTL_SECONDS", 60)
        jobs.PICS_LIBRARIES[second].created_at -= 120
        assert client.get("/api/pics/search", params={"library_id": second}).status_code == 404
        assert set(jobs.PICS_LIBRARIES) == {third}
        assert {p.stem for p in path.parent.glob("*.sqlite")} == {third}
    finally:
        with server.JOBS_LOCK:
            server.JOBS.pop(job_id)


def test_uploaded_pie_curve_exposes_each_precise_peak_separately(tmp_path, monkeypatch):
    monkeypatch.setenv("BL03U_ALLOWED_DATA_ROOTS", str(tmp_path))
    database = _write_test_pics_db(tmp_path / "species.sqlite")
    exact_mz_values = [227.58715739409433, 228.02311680380544]
    curve = (
        "mz,energy,intensity\n"
        f"{exact_mz_values[0]},10.0,1.0\n"
        f"{exact_mz_values[1]},10.0,10.0\n"
        f"{exact_mz_values[0]},11.0,2.0\n"
        f"{exact_mz_values[1]},11.0,20.0\n"
    ).encode()

    response = _client().post(
        "/api/pie/upload_curve",
        params={"database": str(database), "filename": "precise-curves.csv"},
        content=curve,
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["summary"]["curve_count"] == 2
    assert [item["mz"] for item in payload["summary"]["curves"]] == pytest.approx(
        exact_mz_values
    )
    assert [item["mz_rounded"] for item in payload["summary"]["curves"]] == [
        228,
        228,
    ]
    job_id = payload["job_id"]
    for exact_mz in exact_mz_values:
        curve_response = _client().get(f"/api/pie/curve/{job_id}/{exact_mz}")
        assert curve_response.status_code == 200
        assert curve_response.json()["curve"]["mz_exact_mean"] == pytest.approx(exact_mz)
        assert curve_response.json()["curve"]["energies"] == [10.0, 11.0]

    ambiguous = _client().get(f"/api/pie/curve/{job_id}/228")
    assert ambiguous.status_code == 409
    assert "多条精确 PIE 曲线" in ambiguous.json()["detail"]


def test_cleanup_jobs_removes_stale_completed_jobs(monkeypatch):
    monkeypatch.setenv("BL03U_PIE_JOB_TTL_HOURS", "0.001")
    old_job = server.PieJob(id="stale-test-job", status="done")
    old_job.updated_at = time.time() - 10
    active_job = server.PieJob(id="active-test-job", status="running")
    active_job.updated_at = time.time() - 10

    try:
        with server.JOBS_LOCK:
            server.JOBS[old_job.id] = old_job
            server.JOBS[active_job.id] = active_job
        server._cleanup_jobs()
        with server.JOBS_LOCK:
            assert old_job.id not in server.JOBS
            assert active_job.id in server.JOBS
    finally:
        with server.JOBS_LOCK:
            server.JOBS.pop(old_job.id, None)
            server.JOBS.pop(active_job.id, None)


def test_pie_start_job_passes_peak_detection_config(tmp_path, monkeypatch):
    captured: dict[str, object] = {}
    database = _write_test_pics_db(tmp_path / "species.sqlite")

    peak_config = PeakDetectionConfig(
        algorithm="ensemble",
        detection_min_idx=17,
        tof_min_snr=5.5,
    )

    def fake_analyze_pie_folder(folder, **kwargs):
        captured.update(kwargs)
        return pd.DataFrame()

    monkeypatch.setattr(server, "_database_path_from_request", lambda **kwargs: database)
    monkeypatch.setattr(server, "_resolve_path", lambda value: Path(value))
    monkeypatch.setattr(server, "load_peak_detection_config", lambda: peak_config)
    monkeypatch.setattr(
        server,
        "load_normalization_settings",
        lambda: SimpleNamespace(
            pie_photon_mode="first",
            pie_time_normalize=True,
            light_source="io",
            mass_discrimination=1.0,
        ),
    )
    monkeypatch.setattr(server, "analyze_pie_folder", fake_analyze_pie_folder)
    monkeypatch.setattr(server, "build_pie_curves", lambda df: {})
    monkeypatch.setattr(server, "_pie_summary", lambda df, curves: {})
    monkeypatch.setattr(server, "_pie_artifacts", lambda **kwargs: ({}, {}))

    job_id = "peak-config-test"
    payload = server.PieStartPayload(
        folder=str(tmp_path),
        normalize_by_time=False,
    )
    try:
        with server.JOBS_LOCK:
            server.JOBS[job_id] = server.PieJob(id=job_id)
        server._run_pie_job(job_id, payload)
        job = server._get_job(job_id)
        assert job.status == "done"
    finally:
        with server.JOBS_LOCK:
            server.JOBS.pop(job_id, None)

    assert captured["algorithm"] == "tof_physics"
    assert captured["tof_min_snr"] == 5.5
    assert captured["detection_min_idx"] == 17
    assert captured["normalize_by_time"] is False


def test_pie_summary_returns_time_scaling_and_isotope_qc_diagnostics():
    analysis = pd.DataFrame(
        {
            "energy": [9.0, 10.0],
            "file_count": [1, 1],
            "time_normalized": [True, True],
        }
    )
    analysis.attrs["segment_scaling_diagnostics"] = [
        {"segment": 1, "factor": 0.32, "qc_status": "pass"}
    ]
    analysis.attrs["segment_scaling_policy"] = {
        "strategy": "shared_robust_log_median"
    }
    analysis.attrs["isotope_qc"] = [
        {"light_mz": 127, "heavy_mz": 129, "status": "fail"}
    ]
    analysis.attrs["isotope_qc_status"] = "fail"

    summary = server._pie_summary(analysis, {})

    assert summary["normalize_by_time"] is True
    assert summary["segment_scaling_diagnostics"][0]["factor"] == pytest.approx(
        0.32
    )
    assert (
        summary["segment_scaling_policy"]["strategy"]
        == "shared_robust_log_median"
    )
    assert summary["isotope_qc_status"] == "fail"


def test_tof_physics_endpoint_reads_full_tof_grid():
    x = np.arange(5000)
    y = 50*np.exp(-0.5*((x-3500)/2.5)**2)
    body = "\n".join(["Metadata"]*10 + [str(v) for v in y]).encode()
    response = _client().post("/spectrum/peaks", params={"algorithm":"tof_physics"},content=body)
    assert response.status_code == 200
    [peak] = response.json()["peaks"]
    assert peak["time"] == pytest.approx(3501,abs=0.5)
    assert peak["left_bound"] < 3500 < peak["right_bound"]
    assert _client().post("/spectrum/peaks",params={"algorithm":"unknown"},content=body).status_code==422
