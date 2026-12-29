"""
Extractor for Iceland's farmed salmon production and exports (Statistics Iceland).

Source: Hagstofa Íslands PxWeb API (px.hagstofa.is/pxen/api/v1/en), keyless.
  SJA07001  Aquaculture production in Iceland 1984-, by species (tonnes),
            species "Salmo salar".
  SJA04905  Export of aquaculture products 2010-, by species and country,
            species "Salmon", all countries: tonnes (product weight) and FOB ISK
            thousand.
Both tables are annual only; Statistics Iceland publishes no monthly
aquaculture series (monthly salmon exports would need the HS-level external
trade tables, not extracted here).

Output (date = 31 December):
    IS_SALMON_AQUACULTURE_ANNUAL.csv
        date, year, production_t, export_volume_t, export_value_isk_mn, export_price_isk_kg

Publication lag: a few months after year end (2025 available in 2026).

Usage:
    python extractors/is_salmon_aquaculture.py --csv-only   # fetch + save CSV only
    python extractors/is_salmon_aquaculture.py              # pipeline entry (CSV + offline_io hook)
"""
import logging
import sys
from pathlib import Path

import pandas as pd
import requests

from import_utils import save_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

API = "https://px.hagstofa.is/pxen/api/v1/en/Atvinnuvegir/sjavarutvegur"


def jsonstat_to_frame(js: dict, labels: bool = False) -> pd.DataFrame:
    """Flatten a json-stat2 dataset into a long frame (category codes, or labels if asked)."""
    dims, cats = js["id"], []
    for d in dims:
        c = js["dimension"][d]["category"]
        idx = c["index"]
        order = sorted(idx, key=idx.get) if isinstance(idx, dict) else list(idx)
        cats.append([c["label"][k] for k in order] if labels else order)
    mi = pd.MultiIndex.from_product(cats, names=dims)
    vals = js["value"]
    if isinstance(vals, dict):
        full = [None] * len(mi)
        for k, v in vals.items():
            full[int(k)] = v
        vals = full
    return pd.DataFrame({"value": pd.to_numeric(pd.Series(vals), errors="coerce").values}, index=mi).reset_index()


class IcelandSalmonExtractor:
    """Annual Icelandic farmed salmon production and exports."""

    FILENAME = "IS_SALMON_AQUACULTURE_ANNUAL.csv"

    def __init__(self):
        self.session = requests.Session()

    def _post(self, path: str, query: list[dict]) -> pd.DataFrame:
        r = self.session.post(f"{API}/{path}", json={"query": query, "response": {"format": "json-stat2"}},
                              timeout=(30, 120))
        r.raise_for_status()
        return jsonstat_to_frame(r.json(), labels=True)

    def fetch_data(self) -> pd.DataFrame:
        logger.info("Fetching Statistics Iceland SJA07001 and SJA04905")
        prod = self._post("fiskeldi/SJA07001.px",
                          [{"code": "Tegund", "selection": {"filter": "item", "values": ["Salmo salar"]}}])
        prod = prod.rename(columns={"Year": "year"}) if "Year" in prod else prod.rename(columns={"Ár": "year"})
        prod = prod.set_index(prod["year"].astype(int))["value"].rename("production_t")

        exp = self._post("utf/SJA04905.px",
                         [{"code": "Species", "selection": {"filter": "item", "values": ["1"]}},
                          {"code": "Country", "selection": {"filter": "item", "values": ["0"]}}])
        exp["year"] = exp["Year"].astype(int)
        w = exp.pivot(index="year", columns="Unit", values="value")
        vol = w["Tonnes"].rename("export_volume_t")
        val = (w["FOB ISK/1000"] / 1e3).rename("export_value_isk_mn")

        df = pd.concat([prod, vol, val], axis=1)
        df.index.name = "year"
        df = df.reset_index()
        df["export_price_isk_kg"] = (df["export_value_isk_mn"] * 1e3 / df["export_volume_t"]).where(
            df["export_volume_t"] > 0).round(2)
        df.insert(0, "date", pd.to_datetime(df["year"].astype(str) + "-12-31"))
        df = df.dropna(subset=["production_t", "export_volume_t"], how="all").sort_values("date").reset_index(drop=True)
        logger.info(f"{len(df)} years, {df['year'].min()}-{df['year'].max()}")
        return df

    def save_to_csv(self, df: pd.DataFrame):
        o = df.copy()
        o["date"] = o["date"].dt.strftime("%Y-%m-%d")
        path = save_dataset(o, self.FILENAME, index=False)
        logger.info(f"Saved {len(o)} rows to {path}")

    def extract(self) -> pd.DataFrame:
        df = self.fetch_data()
        self.save_to_csv(df)
        return df


def run():
    """Fetch, save CSV and pass the series to the offline_io hook (pipeline entry point)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from offline_io import track_run, record_series  # noqa: E402

    with track_run("is_salmon_aquaculture") as stats:
        df = IcelandSalmonExtractor().extract()
        for col in ["production_t", "export_volume_t", "export_value_isk_mn", "export_price_isk_kg"]:
            db = df.assign(date=df["date"].dt.date, value=pd.to_numeric(df[col], errors="coerce"))
            db = db.dropna(subset=["value"])
            db["dims"] = [{"metric": col}] * len(db)
            res = record_series(db[["date", "value", "dims"]], series_id="IS_SALMON_AQUACULTURE_ANNUAL",
                                run_id=stats["run_id"])
            stats["rows_written"] += res.rows_written
            stats["rows_added"] += res.rows_added
            stats["rows_revised"] += res.rows_revised
        return df


if __name__ == "__main__":
    if "--csv-only" in sys.argv:
        IcelandSalmonExtractor().extract()
    else:
        run()
