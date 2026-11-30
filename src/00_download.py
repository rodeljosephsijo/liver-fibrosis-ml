"""
00_download.py - Download the extra official NHANES tables (CDC/NCHS) used alongside the
user-supplied DEMO, BMX, BIOPRO, CBC and LUX files. Files go to data/external/.

Source: https://wwwn.cdc.gov/nchs/nhanes/  (2017-March 2020 pre-pandemic "P_" files and
August 2021-August 2023 "_L" files)
"""
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
EXT.mkdir(parents=True, exist_ok=True)

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
TABLES = ["GHB", "HDL", "HSCRP", "BPXO", "DIQ", "ALQ", "SMQ", "HEPC", "HEPBD"]
#  GHB  glycohemoglobin (HbA1c)        HDL   HDL cholesterol        HSCRP high-sensitivity CRP
#  BPXO oscillometric blood pressure   DIQ   diabetes questionnaire ALQ   alcohol use
#  SMQ  smoking                        HEPC  hepatitis C            HEPBD hepatitis B

for t in TABLES:
    for year, name in [("2017", f"P_{t}"), ("2021", f"{t}_L")]:
        out = EXT / f"{name}.xpt"
        if out.exists():
            print(f"{name}: already present")
            continue
        urlretrieve(BASE.format(year=year, name=name), out)
        print(f"{name}: downloaded {out.stat().st_size:,} bytes")
