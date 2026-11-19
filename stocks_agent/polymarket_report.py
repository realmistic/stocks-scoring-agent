"""Show open Polymarket questions for tickers or a portfolio JSON file."""

import argparse
import json
from pathlib import Path

from .tools import POLYMARKET_HISTORY_FIDELITY_MINUTES, get_polymarket_stock_markets


def _format_volume(value: float | None) -> str:
    return f"${value:,.2f}" if value is not None else "unavailable"


def _format_elapsed(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds}s"
    hours, minutes = divmod(seconds // 60, 60)
    if hours and minutes:
        return f"{hours}h {minutes}m"
    return f"{hours}h" if hours else f"{minutes}m"


def format_report(report: dict) -> str:
    lines = [f"{report['ticker']} | {report['as_of_utc']} | Requested history {report['history_interval']}"]
    for warning in report["warnings"]:
        lines.append(f"  {warning}")
    if report.get("error"):
        lines.append(f"  {report['error']}")
        return "\n".join(lines)
    if not report["markets"]:
        lines.append("  No matching open questions found in the search results.")
        return "\n".join(lines)
    for number, market in enumerate(report["markets"], 1):
        lines.append(f"{number}. {market['question']}")
        lines.append(f"   24h volume {_format_volume(market['volume_24h_usd'])}"
              f" | Lifetime volume {_format_volume(market['volume_total_usd'])}")
        for outcome in market["outcomes"]:
            probability = outcome["probability_pct"]
            current = f"{probability:.2f}%" if probability is not None else "unavailable"
            points = outcome["history"]
            evolution = "history unavailable"
            if points:
                evolution = " → ".join(
                    f"{point['timestamp_utc'][5:16].replace('T', ' ')} {point['probability_pct']:.2f}%"
                    for point in points
                ) + " UTC"
            change = outcome["history_change_pp"]
            if change is not None:
                elapsed = _format_elapsed(outcome["history_elapsed_seconds"])
                evolution = f"History vs. {elapsed} earlier ({change:+.2f} pp) | {evolution}"
            lines.append(f"   {outcome['outcome']} {current} implied | {evolution}")
        if market["url"]:
            lines.append(f"   {market['url']}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tickers", metavar="TICKER", nargs="*")
    parser.add_argument("--portfolio", type=Path, help="JSON file with positions[].ticker")
    parser.add_argument("--company-name", help="Override the search name for a single ticker")
    parser.add_argument("--limit", type=int, choices=range(1, 11), default=5)
    parser.add_argument("--history", choices=POLYMARKET_HISTORY_FIDELITY_MINUTES, default="1w")
    parser.add_argument("--json", action="store_true", help="Print full reports as JSON")
    args = parser.parse_args()
    if bool(args.tickers) == bool(args.portfolio):
        parser.error("Pass one or more tickers or --portfolio.")
    if args.company_name and len(args.tickers) != 1:
        parser.error("--company-name requires a single ticker.")

    try:
        positions = [{"ticker": ticker, "company_name": args.company_name} for ticker in args.tickers]
        if args.portfolio:
            positions = json.loads(args.portfolio.read_text(encoding="utf-8"))["positions"]
        if not isinstance(positions, list) or not positions:
            parser.error("The portfolio must contain a nonempty positions list.")
        stocks = {}
        for position in positions:
            ticker = position["ticker"].strip().upper()
            name = position.get("company_name")
            if ticker not in stocks or name:
                stocks[ticker] = name
        reports = [get_polymarket_stock_markets(ticker, company_name, args.limit, args.history)
                   for ticker, company_name in stocks.items()]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(reports, indent=2, ensure_ascii=False))
    else:
        for index, report in enumerate(reports):
            if index:
                print()
            print(format_report(report))
    return int(any(report.get("error") for report in reports))


if __name__ == "__main__":
    raise SystemExit(main())
