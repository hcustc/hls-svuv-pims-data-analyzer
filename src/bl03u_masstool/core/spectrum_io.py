from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
FILENAME_REPLICATE_RE = re.compile(r"^(?P<base>.+)-(?P<index>\d{3,})$")


@dataclass
class Spectrum:
    x: np.ndarray
    y: np.ndarray
    metadata_lines: list[str]
    path: str | None = None

    def trimmed(self, start: int) -> Spectrum:
        start = max(0, int(start))
        if start == 0:
            return self
        return Spectrum(
            x=self.x[start:],
            y=self.y[start:],
            metadata_lines=self.metadata_lines,
            path=self.path,
        )


def _read_lines(path: str | Path) -> list[str]:
    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            with open(path, encoding=encoding) as handle:
                return handle.readlines()
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeDecodeError(
        last_error.encoding if last_error else "utf-8",
        last_error.object if last_error else b"",
        last_error.start if last_error else 0,
        last_error.end if last_error else 1,
        f"unable to decode spectrum file as utf-8/utf-8-sig/gb18030: {path}",
    )


def parse_numeric_rows(lines: Iterable[str]) -> tuple[list[str], np.ndarray]:
    """Parse numeric rows from a BL03U spectrum text-like file.

    Lines with one numeric token are treated as intensity-only rows. Lines with
    two or more numeric tokens are retained as numeric rows so two-column files
    can preserve their x axis.
    """
    metadata: list[str] = []
    rows: list[list[float]] = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        values = _parse_numeric_line(line)
        if values:
            rows.append(values)
        else:
            metadata.append(line)

    if not rows:
        return metadata, np.array([], dtype=float)

    max_cols = max(len(row) for row in rows)
    padded = [row + [np.nan] * (max_cols - len(row)) for row in rows]
    return metadata, np.array(padded, dtype=float)


def _parse_numeric_line(line: str) -> list[float] | None:
    tokens = line.replace(",", " ").replace("\t", " ").split()
    if not tokens:
        return None
    try:
        return [float(token) for token in tokens]
    except ValueError:
        return None


def _load_numeric_rows_fast(lines: list[str]) -> np.ndarray | None:
    if not lines:
        return np.array([], dtype=float)
    try:
        return np.loadtxt(lines, dtype=float, ndmin=2)
    except Exception:
        return None


def read_spectrum(
    path: str | Path,
    *,
    header_lines: int | None = None,
    trim_start: int = 0,
    x_start: int = 1,
) -> Spectrum:
    """Read txt/asc/888 spectrum files into x/y arrays."""
    path = Path(path)
    lines = _read_lines(path)
    data_lines = lines[header_lines:] if header_lines is not None else lines
    if header_lines is not None:
        header_metadata = [line.strip() for line in lines[:header_lines] if line.strip()]
        rows = _load_numeric_rows_fast(data_lines)
        if rows is None:
            metadata, rows = parse_numeric_rows(data_lines)
            metadata = header_metadata + metadata
        else:
            metadata = header_metadata
    else:
        metadata, rows = parse_numeric_rows(data_lines)

    if rows.size == 0:
        x = np.array([], dtype=float)
        y = np.array([], dtype=float)
    elif rows.ndim == 2 and rows.shape[1] >= 2 and not np.all(np.isnan(rows[:, 1])):
        x = rows[:, 0].astype(float)
        y = rows[:, 1].astype(float)
    else:
        y = rows[:, 0].astype(float) if rows.ndim == 2 else rows.astype(float)
        x = np.arange(x_start, x_start + len(y), dtype=float)

    if trim_start:
        trim_start = max(0, int(trim_start))
        x = x[trim_start:]
        y = y[trim_start:]

    return Spectrum(x=x, y=y, metadata_lines=metadata, path=str(path))


def read_bl03u_txt(path: str | Path, *, trim_start: int = 4000) -> Spectrum:
    """Read current BL03U TXT files with the usual 10-line header."""
    return read_spectrum(path, header_lines=10, trim_start=trim_start, x_start=1)


def list_spectrum_files(folder: str | Path, suffixes: tuple[str, ...] = (".txt", ".asc", ".888")) -> list[Path]:
    folder = Path(folder)
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in suffixes)


def filename_replicate_key(path: str | Path) -> tuple[Path, str] | None:
    """Return the acquisition-repeat key for names like ``C24110904-0001.txt``."""
    path = Path(path)
    match = FILENAME_REPLICATE_RE.match(path.stem)
    if not match:
        return None
    return path.parent, match.group("base")


def find_filename_replicate_groups(paths: Iterable[str | Path]) -> dict[tuple[Path, str], list[Path]]:
    """Group files by parent directory and filename stem without trailing repeat index."""
    grouped: dict[tuple[Path, str], list[Path]] = {}
    for item in paths:
        path = Path(item)
        key = filename_replicate_key(path)
        if key is not None:
            grouped.setdefault(key, []).append(path)
    return {
        key: sorted(values)
        for key, values in grouped.items()
        if len(values) > 1
    }


def read_folder_spectra(
    folder: str | Path,
    *,
    suffixes: tuple[str, ...] = (".txt",),
    trim_start: int = 4000,
) -> list[Spectrum]:
    return [read_spectrum(path, header_lines=10 if path.suffix.lower() == ".txt" else None, trim_start=trim_start) for path in list_spectrum_files(folder, suffixes)]


def common_tof_axis(spectra: list[Spectrum]) -> np.ndarray:
    """Validate and return the common prefix of unit-spaced TOF coordinates."""
    length = min((len(s.y) for s in spectra), default=0)
    if not length:
        raise ValueError("spectrum files contain no numeric data")
    axis = spectra[0].x[:length]
    if len(axis) != length or not np.isfinite(axis).all() or not np.allclose(np.diff(axis), 1, rtol=0, atol=1e-8):
        raise ValueError("joint detection requires a unit-spaced TOF axis")
    if abs(axis[0] - round(axis[0])) > 1e-6:
        raise ValueError("file_tof coordinates require an integer TOF origin")
    if any(not np.array_equal(axis, s.x[:length]) for s in spectra[1:]):
        raise ValueError("spectra have different TOF grids")
    return axis


def aligned_spectrum_matrix(spectra: list[Spectrum]) -> tuple[float, np.ndarray]:
    """Stack the common acquisition range without shifting any samples."""
    axis = common_tof_axis(spectra)
    return float(axis[0]), np.stack([s.y[:len(axis)] for s in spectra])


def sum_spectra(
    folder: str | Path,
    *,
    suffixes: tuple[str, ...] = (".txt",),
    trim_start: int = 4000,
) -> Spectrum:
    spectra = read_folder_spectra(folder, suffixes=suffixes, trim_start=trim_start)
    if not spectra:
        raise ValueError("no spectrum files found")
    min_len = min(len(item.y) for item in spectra)
    if min_len == 0:
        raise ValueError("spectrum files contain no numeric data")
    y_sum = np.sum([item.y[:min_len] for item in spectra], axis=0)
    x = spectra[0].x[:min_len]
    return Spectrum(x=x, y=y_sum, metadata_lines=[], path=str(folder))


def extract_header_numbers(path: str | Path, max_lines: int = 10) -> list[float]:
    lines = _read_lines(path)[:max_lines]
    values: list[float] = []
    for line in lines:
        match = FLOAT_RE.search(line)
        if match:
            values.append(float(match.group(0)))
    return values


def extract_first_number(line: str) -> float | None:
    match = FLOAT_RE.search(line)
    return float(match.group(0)) if match else None
