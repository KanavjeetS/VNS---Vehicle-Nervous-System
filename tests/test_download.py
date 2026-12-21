from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import pytest

from vns import download as dl

FILES = {"train_FD001.txt": b"1 1 0.1\n", "RUL_FD001.txt": b"112\n"}
EXPECTED = {name: hashlib.sha256(data).hexdigest() for name, data in FILES.items()}


def _zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_extracts_from_nested_archive_and_verifies(tmp_path: Path) -> None:
    inner = _zip({"CMAPSSData/" + n: d for n, d in FILES.items()})
    outer = _zip({"6. Turbofan/CMAPSSData.zip": inner, "readme.txt": b"ignored"})
    written = dl.extract(outer, tmp_path, EXPECTED)
    assert written == sorted(FILES)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(FILES)
    dl.verify(tmp_path, EXPECTED)


def test_member_paths_cannot_escape_the_data_dir(tmp_path: Path) -> None:
    target = tmp_path / "data"
    evil = _zip({"../../" + n: d for n, d in FILES.items()})
    dl.extract(evil, target, EXPECTED)
    assert sorted(p.name for p in target.iterdir()) == sorted(FILES)
    assert not (tmp_path / "train_FD001.txt").exists()


def test_checksum_mismatch_writes_nothing(tmp_path: Path) -> None:
    tampered = _zip({**FILES, "train_FD001.txt": b"tampered\n"})
    with pytest.raises(dl.ChecksumError, match=r"train_FD001\.txt"):
        dl.extract(tampered, tmp_path, EXPECTED)
    assert list(tmp_path.iterdir()) == []


def test_missing_member_is_reported(tmp_path: Path) -> None:
    with pytest.raises(dl.ChecksumError, match=r"missing: train_FD001\.txt"):
        dl.extract(_zip({"RUL_FD001.txt": FILES["RUL_FD001.txt"]}), tmp_path, EXPECTED)


def test_download_uses_local_archive_and_is_idempotent(tmp_path: Path) -> None:
    archive = tmp_path / "CMAPSSData.zip"
    archive.write_bytes(_zip(FILES))
    data_dir = tmp_path / "raw"
    assert dl.download(data_dir, archive_path=archive, expected=EXPECTED) == sorted(FILES)
    archive.unlink()  # second call must not need the archive: files already verify
    assert dl.download(data_dir, archive_path=archive, expected=EXPECTED) == sorted(EXPECTED)


def test_only_https_urls_are_fetched() -> None:
    with pytest.raises(ValueError, match="https"):
        dl._fetch("http://example.com/CMAPSSData.zip")


def test_pinned_checksums_cover_all_twelve_files() -> None:
    assert len(dl.EXPECTED_SHA256) == 12
    assert all(len(h) == 64 for h in dl.EXPECTED_SHA256.values())
