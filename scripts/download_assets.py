"""Download the release archives (large data files, attached to the GitHub release and archived on Zenodo), unpack
them into the repository and verify every file against SHA256SUMS.

  python scripts/download_assets.py                 # all archives listed in assets_urls.txt
  python scripts/download_assets.py --only data     # archives whose name contains "data"
  python scripts/download_assets.py --check-only    # only run the checksum test

assets_urls.txt: one "<url> <sha256 of the archive>" per line (# comments allowed).  Archives are unpacked in the
repository root (they contain repository-relative paths) and then removed unless --keep is given.
"""
import argparse
import hashlib
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urls", default=str(ROOT / "assets_urls.txt"))
    ap.add_argument("--only", default=None)
    ap.add_argument("--dest", default=str(ROOT / "downloads"))
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    if not a.check_only:
        dest = Path(a.dest); dest.mkdir(parents=True, exist_ok=True)
        for line in Path(a.urls).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            url, want = line.split()[:2]
            if "{{" in url:
                sys.exit("assets_urls.txt still holds placeholders; download the archives by hand from the release page")
            name = url.rsplit("/", 1)[-1]
            if a.only and a.only not in name:
                continue
            f = dest / name
            if not f.exists() or sha256(f) != want:
                print("download", url, flush=True)
                urllib.request.urlretrieve(url, f)
            if sha256(f) != want:
                sys.exit(f"checksum mismatch for {name}")
            with tarfile.open(f) as t:
                t.extractall(ROOT, filter="data")
            print("unpacked", name, flush=True)
            if not a.keep:
                f.unlink()
    r = subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=ROOT)
    print("SHA256SUMS: OK" if r.returncode == 0 else "SHA256SUMS: FAILED (missing or modified files above)")
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
