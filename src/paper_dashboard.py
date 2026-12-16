"""Embed the current paper trading journal in the offline research dashboard."""

import argparse
import csv
import json
import re
from pathlib import Path


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def journal_data(journal):
    freeze = journal / "freeze.json"
    frozen = json.loads(freeze.read_text(encoding="utf-8-sig")) if freeze.exists() else {}
    days = [json.loads(path.read_text(encoding="utf-8-sig"))
            for path in sorted((journal / "sessions").glob("*.json"))]
    strategies = "ABCD"
    return {
        "frozen": frozen.get("frozen_at"),
        "capital": frozen.get("capital"),
        "days": [{key: day[key] for key in ("date", "cash_rate", "targets")} for day in days],
        "weekly": {s: read_rows(journal / f"weekly_{s}.csv") for s in strategies},
        "trades": {s: read_rows(journal / f"trades_{s}.csv") for s in strategies},
        "nav": {s: read_rows(journal / f"nav_{s}.csv") for s in strategies},
        "performance": read_rows(journal / "performance.csv"),
    }


def embed(page, journal):
    for part in ("nav", "body", "script"):
        page = re.sub(rf"<!-- paper-{part}-start -->.*?<!-- paper-{part}-end -->", "", page, flags=re.S)
    nav = '<button type="button" data-page="paper">前瞻紙上交易</button>'
    body, script = Path(__file__).with_name("paper_dashboard_template.html").read_text(
        encoding="utf-8"
    ).split("<!-- SCRIPT -->", 1)
    payload = json.dumps(journal_data(journal), ensure_ascii=False, allow_nan=False).replace("</", r"<\/")
    script = script.replace("/*__PAPER__*/null", payload)
    for part, html, anchor in (("nav", nav, "</nav>"), ("body", body, "</main>"),
                               ("script", script, "</body>")):
        before, found, after = page.rpartition(anchor)
        if not found:
            raise ValueError(f"Dashboard is missing {anchor}")
        page = f"{before}<!-- paper-{part}-start -->{html}<!-- paper-{part}-end -->{found}{after}"
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dashboard", type=Path)
    parser.add_argument("journal", type=Path)
    args = parser.parse_args()
    updated = embed(args.dashboard.read_text(encoding="utf-8"), args.journal)
    temporary = args.dashboard.with_suffix(".html.tmp")
    temporary.write_text(updated, encoding="utf-8")
    temporary.replace(args.dashboard)
    print(f"Paper dashboard updated: {args.dashboard}")


if __name__ == "__main__":
    main()
