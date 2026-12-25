"""Tests for DatabaseStore: the assistant must see what the dashboard sees."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from voltedge.ai.executor import ToolExecutor
from voltedge.db.database import Base
from voltedge.db.store import DatabaseStore
from voltedge.models.anomaly import cache

SITE = "LONDON-FACTORY-01"
SITES = [SITE, "DUBAI-OFFICE-01", "ROTTERDAM-WAREHOUSE-01", "FRANKFURT-DC-01"]


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    import voltedge.db.database as dbmod
    from voltedge.db.seeder import seed

    path = tmp_path_factory.mktemp("store") / "energy.db"
    engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dbmod, "engine", engine)
        patch.setattr(dbmod, "Session", sessionmaker(bind=engine))
        Base.metadata.create_all(engine)
        seed()
        cache.invalidate()
        yield DatabaseStore()
        cache.invalidate()


@pytest.fixture
def executor(store):
    return ToolExecutor(store=store, sites=SITES)


def test_lists_the_seeded_sites(store):
    assert store.list_sites() == sorted(SITES)


@pytest.mark.parametrize("layer", ["raw", "processed"])
@pytest.mark.parametrize("days", [1, 7, 90])
def test_reads_only_the_days_asked_for(store, layer, days):
    df = store.read(SITE, layer=layer, days=days)
    assert days * 24 - 1 <= len(df) <= days * 24
    assert df["timestamp"].is_monotonic_increasing


def test_matches_the_readings_on_the_dashboard(store):
    from voltedge.db.loader import load_site_readings
    from voltedge.processing.transformer import EnergyTransformer

    dashboard = EnergyTransformer().transform(load_site_readings(SITE, 24))
    assistant = store.read(SITE, layer="processed", days=1)
    assert assistant["kwh_raw"].sum() == pytest.approx(dashboard["kwh_raw"].sum())


def test_every_reading_says_whether_it_is_an_anomaly(store):
    df = store.read(SITE, layer="processed", days=30)
    assert df[["anomaly_score", "is_anomaly", "anomaly_label"]].notna().all().all()
    assert df["is_anomaly"].any()


def test_unknown_sites_are_empty_not_made_up(store):
    assert store.read("NO-SUCH-SITE", layer="processed", days=7).empty


def test_is_read_only(store):
    with pytest.raises(NotImplementedError):
        store.write(store.read(SITE), site_id=SITE)


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("get_site_summary", {"site_id": SITE}),
        ("get_portfolio_summary", {}),
        ("get_anomalies", {"hours": 168}),
        ("get_forecast", {"site_id": SITE}),
        ("get_esg_metrics", {}),
        ("get_optimization_tips", {"site_id": SITE}),
        ("compare_sites", {"site_a": SITE, "site_b": SITES[1]}),
        ("get_peak_hours", {"site_id": SITE}),
        (
            "run_counterfactual",
            {
                "site_id": SITE,
                "intervention_variable": "temperature_c",
                "intervention_value": 18,
            },
        ),
        (
            "simulate_scenario",
            {"site_id": SITE, "scenario_type": "solar_pv", "simulation_hours": 168},
        ),
    ],
)
def test_every_tool_finds_data(executor, tool, arguments):
    result = executor.execute(tool, arguments)
    assert "error" not in result, result


def test_root_cause_finds_a_flagged_anomaly(executor, store):
    df = store.read(SITE, layer="processed", days=30)
    when = df.loc[df["anomaly_score"].idxmax(), "timestamp"].isoformat()
    result = executor.execute("get_root_cause", {"site_id": SITE, "anomaly_timestamp": when})
    assert "error" not in result, result


def test_summary_has_real_numbers_and_a_trend(executor):
    result = executor.execute("get_site_summary", {"site_id": SITE, "hours": 72})
    assert result["total_kwh"] > 0
    assert result["pct_change"] != 0


def test_anomalies_are_reported(executor):
    result = executor.execute("get_anomalies", {"site_id": SITE, "hours": 168, "min_score": 0})
    assert result["anomaly_count"] > 0
    assert all(anomaly["kwh"] >= 0 for anomaly in result["anomalies"])
