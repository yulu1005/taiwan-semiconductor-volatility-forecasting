"""Build the equal-weight comparison series for the research dashboard."""

import pandas as pd

from model2_execution import execute_plan
from model2_historical_rate import deposit_rate


def equal_weight_nav(processed, tables, year, dates, stock_codes):
    keys = ["date", "sid"]
    samples = pd.read_parquet(processed / "samples.parquet", columns=keys + ["eligible"])
    for filename, columns in (
        ("features_v2.parquet", ["rv20"]),
        ("features_garch_oo.parquet", ["garch_oo5"]),
        ("universe_v3.parquet", ["tradable", "is_decision_wk"]),
        ("model2_sigma_ml_v7.parquet", ["ml"]),
    ):
        samples = samples.merge(
            pd.read_parquet(processed / filename, columns=keys + columns),
            on=keys, validate="one_to_one",
        )
    eligible = samples[
        samples.sid.isin(stock_codes) & samples.eligible & samples.tradable & samples.is_decision_wk
    ].dropna(subset=["rv20", "garch_oo5", "ml"])
    names_by_date = eligible.groupby("date").sid.apply(lambda values: sorted(values)).to_dict()
    weekly = pd.read_csv(tables / f"weekly_A_{year}.csv", parse_dates=["date", "exec"])
    panel = pd.read_parquet(processed / "panel.parquet", columns=["date", "sid", "valid", "aopen", "aclose"])
    panel = panel[panel.valid]
    calendar = pd.DatetimeIndex(sorted(panel.loc[panel.sid.eq("0050"), "date"]))
    next_open = dict(zip(calendar[:-1], calendar[1:]))
    plan = []
    for week in weekly.itertuples():
        names = names_by_date.get(week.date, [])
        if len(names) != week.n or not names or next_open.get(week.date) != week.exec:
            raise ValueError(f"Equal-weight baseline does not match the recorded universe on {week.date}")
        weights = [1 / len(stock_codes)] * len(names)
        risk_weights = pd.Series([1 / len(names)] * len(names)).to_numpy()
        plan.append(dict(date=week.date, sids=names, w=weights, a=sum(weights), sigma_p=float("nan"),
                         method="equal weight", exception=False, rc=risk_weights,
                         b=risk_weights, lam=0, est_fail=False))
    opens = panel.pivot(index="date", columns="sid", values="aopen").reindex(calendar)
    closes = panel.pivot(index="date", columns="sid", values="aclose").reindex(calendar)
    nav, _, _ = execute_plan(plan, calendar, opens, closes, {}, dates[0], dates[-1],
                              capital=300_000_000, deposit_rate=deposit_rate,
                              comm=0.001425, tax=0.003, slip=0.0005)
    if not nav.index.equals(dates):
        raise ValueError("Equal-weight baseline dates differ from the recorded strategy dates.")
    return nav.nav.tolist()
