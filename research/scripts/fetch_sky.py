"""Download NASA SVS public star data for the Kerr ray tracer (384 MB)."""

import hashlib
from pathlib import Path
import urllib.request

URL = "https://assets.science.nasa.gov/content/dam/science/cds/svs/a000000/a004800/a004851/starmap_2020_16k_gal.exr"
FILE = Path(__file__).resolve().parents[1] / "assets" / URL.rsplit("/",1)[1]
SIZE = 384152397
SHA256 = "20363595f309da9626111937d6d75555530937914527abbd6d81132764434aa7"


def main():
    FILE.parent.mkdir(parents=True, exist_ok=True)
    temp = FILE.with_suffix(".part")
    if not FILE.exists():
        with urllib.request.urlopen(URL, timeout=90) as src, temp.open("wb") as dst:
            while chunk := src.read(2**20):
                dst.write(chunk)
                if dst.tell() % (64*2**20) == 0:
                    print(f"Read {dst.tell()/SIZE:.0%}", flush=True)
        if temp.stat().st_size != SIZE:
            raise ValueError("Incomplete EXR")
    src_path = FILE if FILE.exists() else temp
    with src_path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"Unexpected sky data from {src_path}")
    if src_path != FILE:
        temp.replace(FILE)
    print(FILE, digest)


if __name__ == "__main__":
    main()
