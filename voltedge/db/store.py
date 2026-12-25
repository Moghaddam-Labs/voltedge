"""
VoltEdge — Read-only store over the energy database.

The AI assistant asks for data through the BaseStore interface. LocalStore reads
Parquet files, which only exist after the ingestion pipeline has run. The dashboard
uses the SQLite database instead, so the assistant has to read from there too, or
it finds nothing while the charts beside it are full.

Readings go through the same preparation and anomaly detector as the dashboard's.
"""

from __future__ import annotations

import pandas as pd

from voltedge.db import database as _dbmod
from voltedge.db.loader import load_site_readings
from voltedge.db.models import EnergyReading
from voltedge.models.anomaly.cache import get_anomaly_results
from voltedge.processing.transformer import EnergyTransformer
from voltedge.storage.base import BaseStore

# The longest look-back used when preparing data is a week. Without this extra
# history, the first week of every answer couldn't be checked for anomalies.
WARM_UP_DAYS = 7

NOT_SCORED = {"anomaly_score": 0.0, "is_anomaly": False, "anomaly_label": "normal"}


class DatabaseStore(BaseStore):
    """Gives the assistant the readings the dashboard shows."""

    def read(self, site_id: str, layer: str = "raw", days: int = 7) -> pd.DataFrame:
        """
        Recent readings for a site. The "processed" layer adds features and anomalies.

        Unknown sites give an empty DataFrame. The loader would make up simulated
        readings for them, which the assistant could then report as real.
        """
        if site_id not in self.list_sites():
            return pd.DataFrame()

        processed = layer == "processed"
        hours = (days + (WARM_UP_DAYS if processed else 0)) * 24
        df = load_site_readings(site_id, hours)
        if df.empty:
            return df

        if processed:
            df = self._add_anomalies(EnergyTransformer().transform(df), site_id, hours)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
        return df[df["timestamp"] >= cutoff].reset_index(drop=True)

    def write(self, df: pd.DataFrame, site_id: str, layer: str = "raw") -> str:
        raise NotImplementedError("DatabaseStore is read-only. The seeder fills the database.")

    def list_sites(self) -> list[str]:
        _dbmod.init_db()
        with _dbmod.Session() as session:
            return sorted(site for (site,) in session.query(EnergyReading.site_id).distinct())

    @staticmethod
    def _add_anomalies(df: pd.DataFrame, site_id: str, hours: int) -> pd.DataFrame:
        """Add the detector's results, keeping the cleaned kWh that the dashboard totals use."""
        _, scored = get_anomaly_results(site_id, df, hours=hours)
        if scored is None:
            return df.assign(**NOT_SCORED)
        results = scored[["timestamp", *NOT_SCORED]]
        merged = df.merge(results, on="timestamp", how="left")
        for column, value in NOT_SCORED.items():
            merged[column] = merged[column].where(merged[column].notna(), value)
        merged["is_anomaly"] = merged["is_anomaly"].astype(bool)
        return merged
