#!/usr/bin/env python3
"""
Fetch and verify the data for "Wired to Compute?" (proposal, Section 3 / WP0).

    python data/download.py                  # everything the proposal needs (~1.5 GB)
    python data/download.py flywire          # FlyWire release 783 only (~885 MB)
    python data/download.py male             # male CNS v1.0 only (~566 MB)
    python data/download.py --verify-only    # re-check files already on disk

Files go to data/. Re-running resumes interrupted downloads and skips
files that are already verified. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import NamedTuple

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data"

ZENODO = "https://zenodo.org/api/records/10676866/files/{}/content"
# Pinned to a commit, so the annotations cannot change under us.
ANNOTATIONS = (
    "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/"
    "a83b2776d60d5764cef36b927f5f9679c16c47a2/supplemental_files/"
    "Supplemental_file1_neuron_annotations.tsv"
)
MALE = (
    "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/"
    "flat-connectome/{}"
)


class File(NamedTuple):
    url: str
    size: int
    checksum: str  # "algorithm:hexdigest"

    @property
    def name(self) -> str:
        parts = self.url.split("/")
        return parts[-2] if parts[-1] == "content" else parts[-1]


# Sizes and MD5s are the ones Zenodo and Google Cloud Storage publish
# (read 2026-12-07). GitHub publishes none, so that SHA-256 is our own.
DATASETS = {
    "flywire": [
        File(ZENODO.format("proofread_connections_783.feather"), 852_022_274,
             "md5:f48f972d262323a102aed49af1396b8a"),
        File(ZENODO.format("proofread_root_ids_783.npy"), 1_114_168,
             "md5:e0e6c19732fd8c7a4e39a2d170105421"),
        File(ANNOTATIONS, 31_720_298,
             "sha256:b214970b55d2fbe0853bba536fdcb9e28730f4eb7ab06f600491df795da683cd"),
    ],
    "male": [
        # "traced-only" is the 508 MB connection file the proposal budgets for.
        File(MALE.format("connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather"),
             508_025_642, "md5:6601d4ad0afa99fd03eb087965ef2423"),
        File(MALE.format("body-annotations-male-cns-v1.0-minconf-0.5.feather"),
             14_483_314, "md5:50a7718770c57220f160ba4f431ab89e"),
        File(MALE.format("body-neurotransmitters-male-cns-v1.0.feather"),
             43_282_834, "md5:3d842b12fe5c49eefade528d7dd24a1f"),
    ],
}

CHUNK = 1 << 20  # 1 MiB
RETRIES = 5


def verify(path: Path, spec: File) -> bool:
    if not path.is_file() or path.stat().st_size != spec.size:
        return False
    algorithm, expected = spec.checksum.split(":")
    digest = hashlib.new(algorithm)
    with path.open("rb") as fh:
        while block := fh.read(CHUNK):
            digest.update(block)
    return digest.hexdigest() == expected


def fetch(spec: File, part: Path) -> None:
    """Download into `part`, continuing from whatever is already there."""
    have = part.stat().st_size if part.exists() else 0
    if have >= spec.size:
        return  # complete (or too long): let the checksum decide

    request = urllib.request.Request(spec.url)
    if have:
        request.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206:  # server ignored the Range header
            have = 0
        shown = 0.0
        with part.open("ab" if have else "wb") as fh:
            while block := response.read(CHUNK):
                fh.write(block)
                have += len(block)
                if time.monotonic() - shown > 1 or have >= spec.size:
                    shown = time.monotonic()
                    print(f"\r    {have / 1e6:7.1f} / {spec.size / 1e6:.1f} MB "
                          f"({100 * have / spec.size:.0f}%)", end="", flush=True)
    print()


def download(spec: File, outdir: Path) -> bool:
    dest = outdir / spec.name
    part = outdir / (spec.name + ".part")
    print(f"\n{spec.name}")

    if verify(dest, spec):
        print("    already downloaded, checksum OK")
        return True

    for attempt in range(1, RETRIES + 1):
        try:
            fetch(spec, part)
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            print(f"\n    {exc}")
        else:
            if verify(part, spec):
                part.replace(dest)
                print("    checksum OK")
                return True
            if part.stat().st_size >= spec.size:
                print("    checksum mismatch, starting this file again")
                part.unlink()
            else:
                print("    connection closed early")
        if attempt < RETRIES:
            print(f"    retrying ({attempt + 1}/{RETRIES})")
            time.sleep(2**attempt)

    print("    FAILED")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", nargs="?", default="all",
                        choices=["all", *DATASETS])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"target directory (default: {DEFAULT_OUT})")
    parser.add_argument("--verify-only", action="store_true",
                        help="check existing files, download nothing")
    args = parser.parse_args()

    names = DATASETS if args.dataset == "all" else [args.dataset]
    files = [spec for name in names for spec in DATASETS[name]]

    if args.verify_only:
        failed = 0
        for spec in files:
            path = args.out / spec.name
            ok = verify(path, spec)
            failed += not ok
            status = "OK" if ok else "BAD" if path.exists() else "MISSING"
            print(f"{status:8}{spec.name}")
        return 1 if failed else 0

    args.out.mkdir(parents=True, exist_ok=True)
    needed = sum(
        spec.size for spec in files if not (args.out / spec.name).exists())
    free = shutil.disk_usage(args.out).free
    if free < needed:
        print(f"Not enough disk space: need {needed / 1e9:.1f} GB, "
              f"have {free / 1e9:.1f} GB")
        return 1

    print(f"Downloading to {args.out}")
    results = [download(spec, args.out) for spec in files]
    if not all(results):
        print("\nSome files failed. Run the script again to resume.")
        return 1
    print("\nAll files downloaded and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
