#!/usr/bin/env python3
"""Check, and if needed download, the two UCI heart-disease files used by the benchmark.

    python scripts/fetch_data.py                 # check the repository copies, download if missing
    python scripts/fetch_data.py --root DIR      # use another folder as the repository root
    python scripts/fetch_data.py --check-only    # never download; exit 1 if a file is missing or wrong

Files (both datasets are CC BY 4.0, see data/README.md):
    heart+disease/processed.cleveland.data   from https://archive.ics.uci.edu/static/public/45/heart+disease.zip
    statlog+heart/heart.dat                  from https://archive.ics.uci.edu/static/public/145/statlog+heart.zip

The SHA-256 checksums are those of the files as published by UCI (LF line endings). A Windows
checkout with core.autocrlf=true turns LF into CRLF, so a file also passes if it matches after
CRLF -> LF; the code reads both forms identically.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (folder, file kept, sha256 or None, archive url). Files without a checksum are documentation.
DATASETS = [
    {
        "folder": "heart+disease",
        "url": "https://archive.ics.uci.edu/static/public/45/heart+disease.zip",
        "files": {
            "processed.cleveland.data": "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8",
            "heart-disease.names": None,
        },
    },
    {
        "folder": "statlog+heart",
        "url": "https://archive.ics.uci.edu/static/public/145/statlog+heart.zip",
        "files": {
            "heart.dat": "f5f3b4204c285bafadd85cb735f38b47689f2be7047feb172dcbeab648110bf9",
            "heart.doc": None,
        },
    },
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_bytes(data: bytes, expected: str) -> str | None:
    """Return 'exact' or 'crlf' when the content matches, None otherwise."""
    if sha256(data) == expected:
        return "exact"
    if sha256(data.replace(b"\r\n", b"\n")) == expected:
        return "crlf"
    return None


def check_file(path: Path, expected: str | None) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    if expected is None:
        return True, "present"
    how = check_bytes(path.read_bytes(), expected)
    if how == "exact":
        return True, "sha256 ok"
    if how == "crlf":
        return True, "sha256 ok after CRLF -> LF"
    return False, f"sha256 mismatch ({sha256(path.read_bytes())})"


def download(url: str, attempts: int = 3) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "CARE-QSearch-fetch-data"})
    for i in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as exc:  # the UCI server sometimes drops the first connection
            if i == attempts:
                raise
            print(f"  attempt {i} failed ({exc.__class__.__name__}), retrying")
            time.sleep(5 * i)
    raise RuntimeError("unreachable")


def extract(zip_bytes: bytes, names: list[str]) -> dict[str, bytes]:
    """Read the wanted members by base name only; nothing else is written to disk."""
    out: dict[str, bytes] = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            base = info.filename.replace("\\", "/").rsplit("/", 1)[-1]
            if base in names and base not in out and not info.is_dir():
                out[base] = zf.read(info)
    return out


def fetch_dataset(root: Path, ds: dict, check_only: bool) -> bool:
    folder = root / ds["folder"]
    status = {name: check_file(folder / name, sha) for name, sha in ds["files"].items()}
    for name, (ok, msg) in status.items():
        print(f"  {ds['folder']}/{name}: {msg}")
    # Download only when a checksummed data file is missing or wrong.
    need = [n for n, sha in ds["files"].items() if sha is not None and not status[n][0]]
    need_docs = [n for n, sha in ds["files"].items() if sha is None and not status[n][0]]
    if not need and not need_docs:
        return True
    if check_only:
        return not need
    print(f"  downloading {ds['url']}")
    try:
        blob = download(ds["url"])
    except Exception as exc:  # network errors are reported, not raised
        print(f"  download failed: {exc!r}")
        return False
    members = extract(blob, list(ds["files"]))
    ok_all = True
    folder.mkdir(parents=True, exist_ok=True)
    for name in need + need_docs:
        data = members.get(name)
        if data is None:
            print(f"  {name} not found in the archive")
            ok_all = ok_all and ds["files"][name] is None
            continue
        sha = ds["files"][name]
        if sha is not None and check_bytes(data, sha) is None:
            print(f"  {name}: downloaded file has sha256 {sha256(data)}, expected {sha}; not written")
            ok_all = False
            continue
        # Write through a temporary file so an interrupted run never leaves a partial file.
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(folder / name)
        print(f"  wrote {ds['folder']}/{name} ({len(data)} bytes)" + (", sha256 ok" if sha else ""))
    return ok_all


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(ROOT), help="repository root (default: this repository)")
    ap.add_argument("--check-only", action="store_true", help="never download")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    print(f"data folder root: {root}")
    ok = all([fetch_dataset(root, ds, args.check_only) for ds in DATASETS])
    print("data check: OK" if ok else "data check: FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
