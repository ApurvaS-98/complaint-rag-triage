"""Download the CFPB complaint narratives archive files needed for this project.

The CFPB stopped publishing complaint narratives on Aug 14, 2026. The historical narratives
live in the FOIA Reading Room archive, split into 21 zip files by date range:
https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/

Our window is July 2025 - June 2026, which is covered by files #12 to #19 (~350 MB in total).

Usage:  python -m src.download_data
"""
from pathlib import Path
import urllib.request

BASE_URL = "https://files.consumerfinance.gov/f/documents/"
FILES = [
    "CCDB_Export_12_July_2025_through_August_2025.zip",
    "CCDB_Export_13_September_2025_through_October_2025.zip",
    "CCDB_Export_14_November_2025_through_December_2025.zip",
    "CCDB_Export_15_January_2026_through_February_2026.zip",
    "CCDB_Export_16_March_2026.zip",
    "CCDB_Export_17_April_2026.zip",
    "CCDB_Export_18_May_2026.zip",
    "CCDB_Export_19_June_2026.zip",
]
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "narratives_archive"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = RAW_DIR / name
        if target.exists():
            print(f"already have  {name}")
            continue
        print(f"downloading   {name} ...")
        urllib.request.urlretrieve(BASE_URL + name, target)
        print(f"   saved {target.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
