"""
Download the UCI Electricity Load Diagrams 2011-2014 dataset.
370 Portuguese consumers, 15-min resolution, 2011-2014.
License: CC BY 4.0
"""
import io
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00321/LD2011_2014.txt.zip"
ZIP_PATH = DATA_DIR / "LD2011_2014.txt.zip"
TXT_PATH = DATA_DIR / "LD2011_2014.txt"


def download_file(url: str, dest: Path, chunk_size: int = 8192) -> None:
    """Download with progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        desc=dest.name, total=total, unit="B", unit_scale=True, unit_divisor=1024
    ) as bar:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            f.write(chunk)
            bar.update(len(chunk))


def extract_zip(zip_path: Path, dest: Path) -> None:
    """Extract a zip file, skipping macOS metadata."""
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.namelist() if not m.startswith("__MACOSX")]
        for member in members:
            z.extract(member, dest)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if TXT_PATH.exists():
        print(f"Data already exists at {TXT_PATH}")
        return

    if not ZIP_PATH.exists():
        print(f"Downloading from {URL} ...")
        download_file(URL, ZIP_PATH)
    else:
        print("Zip already downloaded.")

    print("Extracting ...")
    extract_zip(ZIP_PATH, DATA_DIR)

    # The zip contains the txt in the root
    extracted = DATA_DIR / "LD2011_2014.txt"
    if extracted.exists() and extracted != TXT_PATH:
        extracted.rename(TXT_PATH)

    if TXT_PATH.exists():
        size_mb = TXT_PATH.stat().st_size / (1024 * 1024)
        print(f"Done. Extracted {TXT_PATH.name} ({size_mb:.1f} MB)")
    else:
        print("ERROR: extracted file not found.")


if __name__ == "__main__":
    main()
