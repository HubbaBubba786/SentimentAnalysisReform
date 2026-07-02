"""
gdelt_direct_download.py


Downloads GDELT data WITHOUT using the unreliable DOC 2.0 API.

Uses THREE reliable methods in order:
  1. GDELT GKG (Global Knowledge Graph) direct CSV files - no API needed
  2. GDELT Events CSV files - direct download, always works
  3. gdeltPyR Python library - wraps the CSV approach cleanly

Run this standalone:  python gdelt_direct_download.py
It saves:  data/raw/gdelt_raw.csv
"""

import os, re, io, time, zipfile, requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

os.makedirs("data/raw", exist_ok=True)

IMMIGRATION_KEYWORDS = [
    "immigration","immigrant","asylum","refugee","migrant",
    "small boats","channel crossing","illegal","net migration",
    "reform uk","farage","rwanda","deportation","border"
]

def keyword_match(text):
    if not isinstance(text, str): return False
    t = text.lower()
    return any(k in t for k in IMMIGRATION_KEYWORDS)

# METHOD 1: gdeltPyR — clean Python wrapper around direct CSVs

def try_gdeltpyr():
    """
    gdeltPyR downloads GDELT Event data directly from GDELT's S3/GCS mirrors.
    No API key, no rate limits, very reliable.
    Install: pip install gdeltPyR
    """
    try:
        import gdelt
    except ImportError:
        print("  Installing gdeltPyR...")
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "pip", "install", "gdeltPyR", "-q"])
        try:
            import gdelt
        except ImportError:
            print("  gdeltPyR install failed")
            return pd.DataFrame()

    print("\n[Method 1] gdeltPyR direct download...")
    gd = gdelt.gdelt(version=2)

    all_dfs = []

    # Download by quarter to keep requests manageable
    quarters = [
        ("2018 Jan 1", "2018 Apr 1"),
        ("2018 Apr 1", "2018 Jul 1"),
        ("2018 Jul 1", "2018 Oct 1"),
        ("2018 Oct 1", "2019 Jan 1"),
        ("2019 Jan 1", "2019 Apr 1"),
        ("2019 Apr 1", "2019 Jul 1"),
        ("2019 Jul 1", "2019 Oct 1"),
        ("2019 Oct 1", "2020 Jan 1"),
        ("2020 Jan 1", "2020 Jul 1"),
        ("2020 Jul 1", "2021 Jan 1"),
        ("2021 Jan 1", "2021 Jul 1"),
        ("2021 Jul 1", "2022 Jan 1"),
        ("2022 Jan 1", "2022 Jul 1"),
        ("2022 Jul 1", "2023 Jan 1"),
        ("2023 Jan 1", "2023 Jul 1"),
        ("2023 Jul 1", "2024 Jan 1"),
        ("2024 Jan 1", "2024 Jul 1"),
        ("2024 Jul 1", "2025 Jan 1"),
    ]

    for start, end in quarters:
        try:
            df = gd.Search([start, end], table="events", coverage=True)
            if df is not None and not df.empty:
                # Filter for UK actors/locations
                uk_mask = (
                    df.get("Actor1CountryCode","").str.contains("GBR|UK", na=False) |
                    df.get("Actor2CountryCode","").str.contains("GBR|UK", na=False) |
                    df.get("ActionGeo_CountryCode","").str.contains("UK", na=False)
                )
                uk_df = df[uk_mask].copy() if uk_mask.any() else pd.DataFrame()
                if not uk_df.empty:
                    all_dfs.append(uk_df)
                    print(f"  {start}: {len(uk_df)} UK events")
            time.sleep(1)
        except Exception as e:
            print(f"  {start}: {e}")

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        # GDELT events have SQLDATE and AvgTone columns
        if "SQLDATE" in combined.columns:
            combined["date"] = pd.to_datetime(combined["SQLDATE"].astype(str), format="%Y%m%d", errors="coerce")
        if "AvgTone" in combined.columns:
            combined.rename(columns={"AvgTone": "tone"}, inplace=True)
        return combined
    return pd.DataFrame()


# METHOD 2: Direct GDELT GKG CSV downloads (most reliable)

def try_gkg_direct():
    """
    Downloads the GDELT Global Knowledge Graph (GKG) master file list
    and pulls monthly summary files. GKG includes themes, tone, and URLs
    for every article GDELT has indexed. No API, just direct CSV downloads.
    """
    print("\n[Method 2] GDELT GKG direct CSV download...")

    # GKG has daily files. We use the monthly master CSV approach.
    # Each daily file is at: http://data.gdeltproject.org/gdeltv2/YYYYMMDDHHMMSS.gkg.csv.zip
    # We sample one file per month (the 1st of each month at midnight)

    all_rows = []
    base_url = "http://data.gdeltproject.org/gdeltv2/"

    # Sample dates: 1st of each month from 2018 to 2024
    sample_dates = []
    for year in range(2018, 2025):
        for month in range(1, 13):
            sample_dates.append(f"{year}{month:02d}01000000")

    GKG_COLS = [
        "GKGRECORDID","DATE","SourceCollectionIdentifier","SourceCommonName",
        "DocumentIdentifier","Counts","V2Counts","Themes","V2Themes",
        "Locations","V2Locations","Persons","V2Persons","Organizations",
        "V2Organizations","V2Tone","Dates","GCAM","SharingImage",
        "RelatedImages","SocialImageEmbeds","SocialVideoEmbeds","Quotations",
        "AllNames","Amounts","TranslationInfo","Extras"
    ]

    for date_str in sample_dates:
        url = f"{base_url}{date_str}.gkg.csv.zip"
        try:
            r = requests.get(url, timeout=30, stream=True)
            if r.status_code == 200:
                z = zipfile.ZipFile(io.BytesIO(r.content))
                fname = z.namelist()[0]
                with z.open(fname) as f:
                    df = pd.read_csv(f, sep="\t", header=None,
                                     names=GKG_COLS[:min(len(GKG_COLS), 27)],
                                     on_bad_lines="skip", low_memory=False)

                # Filter for UK sources and immigration themes
                has_uk = df["SourceCommonName"].str.contains(
                    r"\.co\.uk|bbc|guardian|telegraph|mail|sun|mirror|times",
                    case=False, na=False
                )
                has_theme = df["V2Themes"].str.contains(
                    r"MIGRATION|ASYLUM|REFUGEE|ILLEGAL_IMMIGR|BORDER",
                    case=False, na=False
                )
                filtered = df[has_uk | has_theme].copy()

                if not filtered.empty:
                    # Parse tone from V2Tone field (format: tone,pos,neg,polarity,...)
                    def parse_tone(t):
                        try: return float(str(t).split(",")[0])
                        except: return np.nan

                    filtered["tone"]   = filtered["V2Tone"].apply(parse_tone)
                    filtered["date"]   = pd.to_datetime(date_str[:8], format="%Y%m%d", errors="coerce")
                    filtered["title"]  = filtered["SourceCommonName"].fillna("")
                    filtered["url"]    = filtered["DocumentIdentifier"].fillna("")
                    filtered["domain"] = filtered["SourceCommonName"].fillna("")

                    all_rows.append(filtered[["date","title","url","domain","tone"]])
                    print(f"  {date_str[:8]}: {len(filtered)} UK immigration articles")
                else:
                    print(f"  {date_str[:8]}: 0 matching articles")
            else:
                print(f"  {date_str[:8]}: HTTP {r.status_code}")
        except Exception as e:
            print(f"  {date_str[:8]}: {e}")
        time.sleep(1.5)

    if all_rows:
        return pd.concat(all_rows, ignore_index=True)
    return pd.DataFrame()



# METHOD 3: GDELT Events 1.0 (older but very reliable CSV files)

def try_events_v1():
    """
    GDELT 1.0 events are available as annual CSV files.
    Much simpler and more reliable than the API.
    Each row is an event with GoldsteinScale and AvgTone.
    """
    print("\n[Method 3] GDELT Events 1.0 annual CSV files...")

    all_dfs = []
    base = "http://data.gdeltproject.org/events/"

    COLS_V1 = [
        "GlobalEventID","SQLDATE","MonthYear","Year","FractionDate",
        "Actor1Code","Actor1Name","Actor1CountryCode","Actor1KnownGroupCode",
        "Actor1EthnicCode","Actor1Religion1Code","Actor1Religion2Code",
        "Actor1Type1Code","Actor1Type2Code","Actor1Type3Code",
        "Actor2Code","Actor2Name","Actor2CountryCode","Actor2KnownGroupCode",
        "Actor2EthnicCode","Actor2Religion1Code","Actor2Religion2Code",
        "Actor2Type1Code","Actor2Type2Code","Actor2Type3Code",
        "IsRootEvent","EventCode","EventBaseCode","EventRootCode",
        "QuadClass","GoldsteinScale","NumMentions","NumSources","NumArticles",
        "AvgTone","Actor1Geo_Type","Actor1Geo_FullName","Actor1Geo_CountryCode",
        "Actor1Geo_ADM1Code","Actor1Geo_Lat","Actor1Geo_Long","Actor1Geo_FeatureID",
        "Actor2Geo_Type","Actor2Geo_FullName","Actor2Geo_CountryCode",
        "Actor2Geo_ADM1Code","Actor2Geo_Lat","Actor2Geo_Long","Actor2Geo_FeatureID",
        "ActionGeo_Type","ActionGeo_FullName","ActionGeo_CountryCode",
        "ActionGeo_ADM1Code","ActionGeo_Lat","ActionGeo_Long","ActionGeo_FeatureID",
        "DATEADDED","SOURCEURL"
    ]

    for year in range(2018, 2025):
        url = f"{base}{year}.export.CSV.zip"
        print(f"  Downloading {year}... (may take 30–60s, file is ~100MB)")
        try:
            r = requests.get(url, timeout=120, stream=True)
            if r.status_code == 200:
                z = zipfile.ZipFile(io.BytesIO(r.content))
                fname = z.namelist()[0]
                with z.open(fname) as f:
                    df = pd.read_csv(f, sep="\t", header=None,
                                     names=COLS_V1, on_bad_lines="skip",
                                     low_memory=False, usecols=[
                                         "SQLDATE","Actor1Name","Actor1CountryCode",
                                         "Actor2Name","Actor2CountryCode",
                                         "ActionGeo_CountryCode","AvgTone",
                                         "GoldsteinScale","NumMentions","SOURCEURL"
                                     ])

                # UK filter
                uk = (
                    df["Actor1CountryCode"].isin(["GBR","UKG"]) |
                    df["Actor2CountryCode"].isin(["GBR","UKG"]) |
                    df["ActionGeo_CountryCode"].isin(["UK","GBR"])
                )
                # Immigration actor filter
                imm = (
                    df["Actor1Name"].str.contains(
                        r"IMMIGR|ASYLUM|REFUGEE|MIGRANT|REFORM UK|FARAGE",
                        case=False, na=False) |
                    df["Actor2Name"].str.contains(
                        r"IMMIGR|ASYLUM|REFUGEE|MIGRANT|REFORM UK|FARAGE",
                        case=False, na=False)
                )
                filtered = df[uk & imm].copy()
                filtered["date"]   = pd.to_datetime(
                    filtered["SQLDATE"].astype(str), format="%Y%m%d", errors="coerce")
                filtered["tone"]   = pd.to_numeric(filtered["AvgTone"], errors="coerce")
                filtered["title"]  = filtered["Actor1Name"].fillna("") + " — " + filtered["Actor2Name"].fillna("")
                filtered["url"]    = filtered["SOURCEURL"].fillna("")
                filtered["domain"] = filtered["SOURCEURL"].str.extract(r"https?://([^/]+)")[0].fillna("")

                all_dfs.append(filtered[["date","title","url","domain","tone"]])
                print(f"  {year}: {len(filtered)} UK immigration events")
            else:
                print(f"  {year}: HTTP {r.status_code}")
        except Exception as e:
            print(f"  {year}: {e}")

    if all_dfs:
        return pd.concat(all_dfs, ignore_index=True)
    return pd.DataFrame()


# MAIN

if __name__ == "__main__":
    print("GDELT Direct Download (no API)")
    print("="*50)
    print("Trying methods in order until one works...\n")

    df = pd.DataFrame()

    # Try Method 1 first (gdeltPyR)
    df = try_gdeltpyr()
    if df.empty:
        print("  Method 1 failed, trying Method 2...")
        df = try_gkg_direct()
    if df.empty:
        print("  Method 2 failed, trying Method 3 (large files, ~700MB total)...")
        df = try_events_v1()

    if not df.empty:
        df = df.dropna(subset=["date"])
        df = df[(df["date"] >= pd.Timestamp("2018-01-01")) &
                (df["date"] <= pd.Timestamp("2024-12-31"))]
        df.to_csv("data/raw/gdelt_raw.csv", index=False)
        print(f"\n✓ Saved {len(df)} rows → data/raw/gdelt_raw.csv")
        print(f"  Date range: {df['date'].min().date()} to {df['date'].max().date()}")
        print(f"  Now run:  python run_all.py --skip-collect")
    else:
        print("\n✗ All methods failed. See manual fallback instructions below.")
        print("""
MANUAL FALLBACK — use GDELT's online query tool:
  1. Go to: https://api.gdeltproject.org/api/v2/doc/doc?
            query=immigration+asylum+UK&mode=artlist&
            maxrecords=250&format=csv&startdatetime=20180101000000
            &enddatetime=20241231235959
  2. Save the result as data/raw/gdelt_raw.csv
  3. Run: python run_all.py --skip-collect
        """)
