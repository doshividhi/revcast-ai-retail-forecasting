"""Download the default dataset: UCI Online Retail II (1,067,371 invoice lines, Dec 2009 - Dec 2011).

Licence CC0. Source: Chen, D. (2012), UCI Machine Learning Repository, doi:10.24432/C5CG6D.
Fetched from the onlineretail2 R data package on GitHub, which packages the same file,
so no account or Excel parsing is needed.
"""

import tempfile
import urllib.request
from pathlib import Path

import pyreadr

URL = "https://raw.githubusercontent.com/allanvc/onlineretail2/master/data/onlineretail2.rda"
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "online_retail_ii.parquet"

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        rda = Path(tmp) / "onlineretail2.rda"
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, rda)
        df = pyreadr.read_r(str(rda))["onlineretail2"]
    df.to_parquet(OUT, index=False)
    print(f"saved {len(df):,} rows to {OUT}")
