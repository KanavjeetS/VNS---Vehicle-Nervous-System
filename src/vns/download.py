"""Fetch NASA C-MAPSS and verify every file against pinned SHA-256 checksums."""

from __future__ import annotations

import hashlib
import io
import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Final

# Official distribution listed on data.nasa.gov ("CMAPSS Jet Engine Simulated Data").
CMAPSS_URL: Final = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
MAX_DOWNLOAD_BYTES: Final = 64 * 1024 * 1024  # the archive is ~12 MB; refuse anything absurd

# SHA-256 of each extracted text file. Computed from the copy of the original C-MAPSS files
# that was previously committed to this repository (header rows match the NASA readme).
EXPECTED_SHA256: Final[Mapping[str, str]] = {
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "RUL_FD002.txt": "c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b",
    "RUL_FD003.txt": "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb",
    "RUL_FD004.txt": "196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "test_FD002.txt": "de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02",
    "test_FD003.txt": "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
    "test_FD004.txt": "1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5",
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "train_FD002.txt": "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f",
    "train_FD003.txt": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
    "train_FD004.txt": "27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218",
}


class ChecksumError(RuntimeError):
    """A file did not match its pinned SHA-256."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(data_dir: Path, expected: Mapping[str, str] = EXPECTED_SHA256) -> None:
    """Raise if any expected file is missing or has the wrong checksum."""
    problems: list[str] = []
    for name, want in sorted(expected.items()):
        path = data_dir / name
        if not path.is_file():
            problems.append(f"missing: {name}")
        elif (got := sha256_file(path)) != want:
            problems.append(f"checksum mismatch: {name} (got {got[:12]}..., want {want[:12]}...)")
    if problems:
        raise ChecksumError("; ".join(problems))


def _fetch(url: str, timeout: float = 60.0) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("only https:// URLs are allowed")
    request = urllib.request.Request(url, headers={"User-Agent": "vns-rul-downloader"})  # noqa: S310
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        data: bytes = response.read(MAX_DOWNLOAD_BYTES + 1)
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"download exceeds {MAX_DOWNLOAD_BYTES} bytes; refusing")
    return data


def _iter_archives(archive: zipfile.ZipFile, depth: int = 0) -> list[zipfile.ZipFile]:
    """The archive itself plus any nested .zip members (NASA's bundle nests CMAPSSData.zip)."""
    found = [archive]
    if depth >= 2:
        return found
    for info in archive.infolist():
        if info.filename.lower().endswith(".zip") and info.file_size <= MAX_DOWNLOAD_BYTES:
            inner = zipfile.ZipFile(io.BytesIO(archive.read(info)))
            found.extend(_iter_archives(inner, depth + 1))
    return found


def extract(
    archive_bytes: bytes, data_dir: Path, expected: Mapping[str, str] = EXPECTED_SHA256
) -> list[str]:
    """Extract only the expected files (matched by base name) and verify them.

    Member paths inside the archive are never used to build output paths, so a malicious
    archive cannot write outside ``data_dir``. Files are written to a temporary directory and
    moved into place only after every checksum matches.
    """
    wanted = set(expected)
    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir) as tmp_name:
        tmp = Path(tmp_name)
        written: list[str] = []
        for archive in _iter_archives(zipfile.ZipFile(io.BytesIO(archive_bytes))):
            for info in archive.infolist():
                base = PurePosixPath(info.filename.replace("\\", "/")).name
                if base not in wanted or base in written or info.is_dir():
                    continue
                if info.file_size > MAX_DOWNLOAD_BYTES:
                    raise ValueError(f"{base}: member larger than {MAX_DOWNLOAD_BYTES} bytes")
                (tmp / base).write_bytes(archive.read(info))
                written.append(base)
        verify(tmp, expected)
        for name in written:
            shutil.move(str(tmp / name), data_dir / name)
    return sorted(written)


def download(
    data_dir: Path,
    url: str = CMAPSS_URL,
    archive_path: Path | None = None,
    expected: Mapping[str, str] = EXPECTED_SHA256,
) -> list[str]:
    """Download (or read a local copy of) the C-MAPSS archive into ``data_dir`` and verify it.

    Already-present files that pass verification are left alone.
    """
    try:
        verify(data_dir, expected)
        return sorted(expected)
    except ChecksumError:
        pass
    archive_bytes = archive_path.read_bytes() if archive_path is not None else _fetch(url)
    return extract(archive_bytes, data_dir, expected)
