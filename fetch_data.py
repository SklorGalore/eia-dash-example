"""Fetch public Form EIA-930 six-month balance CSV files into data/raw/."""

from __future__ import annotations

import pathlib
import sys
import requests

BASE_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles"
CANDIDATE_PERIODS = [
    "2026_Jul_Dec",
    "2026_Jan_Jun",
    "2025_Jul_Dec",
    "2025_Jan_Jun",
    "2024_Jul_Dec",
    "2024_Jan_Jun",
    "2023_Jul_Dec",
    "2023_Jan_Jun",
]

RAW_DIR = pathlib.Path(__file__).resolve().parent / "data" / "raw"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; EIA-Load-Profile-Viewer/1.0)"}


def discover_available_files(max_files: int = 5) -> list[tuple[str, str, int]]:
    found: list[tuple[str, str, int]] = []
    for period in CANDIDATE_PERIODS:
        filename = f"EIA930_BALANCE_{period}.csv"
        url = f"{BASE_URL}/{filename}"
        try:
            resp = requests.head(url, headers=HEADERS, timeout=20, allow_redirects=True)
        except requests.RequestException as exc:
            print(f"[warn] HEAD failed for {filename}: {exc}", file=sys.stderr)
            continue
        if resp.status_code == 200:
            size = int(resp.headers.get("Content-Length", "0") or 0)
            print(f"[ok] Available: {filename} ({size / 1_048_576:.1f} MB)")
            found.append((period, url, size))
            if len(found) >= max_files:
                break
        else:
            print(f"[skip] {filename} -> HTTP {resp.status_code}")
    return found


def download_files(max_files: int = 5) -> list[pathlib.Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    available = discover_available_files(max_files=max_files)
    if not available:
        raise RuntimeError("No EIA-930 six-month balance CSV files could be located.")

    downloaded: list[pathlib.Path] = []
    # Keep up to 4 full files (or 5 if the newest is a partial half-year < 20 MB)
    target = available[:4]
    if len(available) >= 5 and available[0][2] > 0 and available[0][2] < 20_000_000:
        target = available[:5]

    for period, url, expected_size in target:
        dest = RAW_DIR / f"EIA930_BALANCE_{period}.csv"
        if dest.exists() and (expected_size == 0 or dest.stat().st_size == expected_size):
            print(f"[cached] {dest.name} ({dest.stat().st_size / 1_048_576:.1f} MB)")
            downloaded.append(dest)
            continue

        print(f"[downloading] {url} -> {dest.name} ...")
        with requests.get(url, headers=HEADERS, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            tmp = dest.with_suffix(".csv.part")
            written = 0
            with tmp.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if chunk:
                        fh.write(chunk)
                        written += len(chunk)
            tmp.replace(dest)
        print(f"[saved] {dest.name} ({written / 1_048_576:.1f} MB)")
        downloaded.append(dest)

    return downloaded


if __name__ == "__main__":
    files = download_files(max_files=5)
    print(f"Done. {len(files)} files ready in {RAW_DIR}")
