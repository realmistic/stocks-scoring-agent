"""Simple portfolio thesis alert: check a few basic thresholds per ticker and
send a plain-text Telegram digest.

This intentionally stays minimal: no custom schema classes, no severity
levels, no HTML reports or graders. It reuses the existing ``tools.py``
functions as-is and just checks straightforward conditions:

- PE ratio above a configured maximum
- Price down more than a configured percentage from its period high
- News containing any configured watch keywords

Example portfolio config (see ``examples/portfolio.json``):

    {
      "name": "My portfolio",
      "positions": [
        {
          "ticker": "NVDA",
          "thesis": "AI data-center demand supports premium valuation.",
          "max_pe_ratio": 80,
          "max_distance_from_high_pct": -15,
          "watch_keywords": ["export restriction"]
        }
      ]
    }
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from .tools import (
    get_company_info_basic,
    get_historical_prices,
    get_reddit_discussions_by_impact,
    get_ticker_news,
    search_news_by_ticker,
)


def load_portfolio(path: str) -> dict[str, Any]:
    """Load a portfolio JSON config from disk."""

    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_configured_portfolio(path: str | None = None) -> dict[str, Any]:
    """Load an explicit file, an environment config, or the example portfolio."""
    raw = os.getenv("PORTFOLIO_JSON")
    try:
        if path or not raw:
            default = '.portfolio/portfolio.json' if os.path.isfile('.portfolio/portfolio.json') else 'examples/portfolio.json'
            portfolio = load_portfolio(path or os.getenv("PORTFOLIO_PATH") or default)
        else:
            portfolio = json.loads(raw)
    except (OSError, ValueError):
        raise ValueError("Could not load portfolio JSON. Check the file or PORTFOLIO_JSON.") from None
    positions = portfolio.get("positions") if isinstance(portfolio, dict) else None
    if not isinstance(positions, list) or not positions or any(
        not isinstance(position, dict)
        or not isinstance(position.get("ticker"), str)
        or not position["ticker"].strip()
        for position in positions
    ):
        raise ValueError("Portfolio JSON needs a nonempty positions list with a ticker in each position.")
    return portfolio


def check_position(position: dict[str, Any]) -> list[str]:
    """Check one portfolio position against its configured thresholds.

    Returns a list of plain-text alert lines (empty if nothing to flag).
    """

    ticker = position["ticker"]
    alerts: list[str] = []

    max_pe_ratio = position.get("max_pe_ratio")
    if max_pe_ratio is not None:
        try:
            info = get_company_info_basic(ticker)
            pe_ratio = info.get("pe_ratio")
            if isinstance(pe_ratio, (int, float)) and pe_ratio > max_pe_ratio:
                alerts.append(
                    f"PE ratio {pe_ratio:.1f} is above your max of {max_pe_ratio}."
                )
        except Exception as exc:
            alerts.append(f"Error fetching company info for {ticker}: {exc}")

    max_distance_from_high_pct = position.get("max_distance_from_high_pct")
    if max_distance_from_high_pct is not None:
        try:
            prices = get_historical_prices(ticker, period="6mo", interval="1d")
            distance_from_high_pct = prices.get("distance_from_high_pct")
            if isinstance(distance_from_high_pct, (int, float)) and (
                distance_from_high_pct < max_distance_from_high_pct
            ):
                alerts.append(
                    f"Price is {distance_from_high_pct:.1f}% below its 6-month high "
                    f"(threshold {max_distance_from_high_pct}%)."
                )
        except Exception as exc:
            alerts.append(f"Error fetching price history for {ticker}: {exc}")

    watch_keywords = position.get("watch_keywords") or []
    if watch_keywords:
        alerts.extend(_check_watch_keywords(ticker, watch_keywords))

    return alerts


def _check_watch_keywords(ticker: str, watch_keywords: list[str]) -> list[str]:
    """Check news for watch keywords with a two-tier fallback chain.

    1. ``get_ticker_news`` (yfinance) -- free and fast, but occasionally
       errors out (e.g. Yahoo rate-limiting).
    2. ``search_news_by_ticker`` (Polygon-backed index) -- fast, free-text
       search over ~5000 recent articles, used if yfinance news fails.
    3. ``get_reddit_discussions_by_impact`` (LLM-driven, requires
       ``XAI_API_KEY``) -- slower and costs an API call, used only if both
       of the above fail.
    """

    errors: list[str] = []

    try:
        news = get_ticker_news(ticker, limit=10)
        matches = _find_keyword_matches(news, watch_keywords)
        return [
            f'News matched keyword "{keyword}": {title} ({link})'
            for keyword, title, link in matches
        ]
    except Exception as exc:
        errors.append(f"news: {exc}")

    try:
        polygon = search_news_by_ticker(ticker, num_results=20)
        if polygon.get("error"):
            errors.append(f"polygon: {polygon['error']}")
        else:
            # Reached Polygon successfully (even with zero matches) -- no
            # need to fall back further.
            matched = _find_keyword_matches_in_articles(
                polygon.get("data", []), watch_keywords
            )
            return [
                f'News matched keyword "{keyword}": {title} ({link})'
                for keyword, title, link in matched
            ]
    except Exception as exc:
        errors.append(f"polygon: {exc}")

    try:
        reddit = get_reddit_discussions_by_impact(ticker, max_posts=5, days_back=7)
        if not reddit.get("success"):
            errors.append(f"reddit: {reddit.get('error')}")
            return [f"Error checking news/keywords for {ticker}: {'; '.join(errors)}"]
        response_text = str(reddit.get("response", "")).lower()
        matched_keywords = [
            keyword for keyword in watch_keywords if keyword.lower() in response_text
        ]
        if matched_keywords:
            return [
                "News and Polygon search failed; Reddit discussion mentions "
                f"watch keyword(s): {', '.join(matched_keywords)}."
            ]
        return []
    except Exception as exc:
        errors.append(f"reddit: {exc}")
        return [f"Error checking news/keywords for {ticker}: {'; '.join(errors)}"]


def _find_keyword_matches_in_articles(
    articles: list[dict[str, Any]], keywords: list[str]
) -> list[tuple[str, str, str]]:
    """Return (keyword, title, link) triples for Polygon-indexed articles matching keywords."""

    lowered_keywords = [keyword.lower() for keyword in keywords]
    matches: list[tuple[str, str, str]] = []
    for article in articles:
        if not isinstance(article, dict):
            continue
        title = str(article.get("title", ""))
        description = str(article.get("description", ""))
        link = str(article.get("article_url", ""))
        haystack = f"{title} {description}".lower()
        for keyword, lowered in zip(keywords, lowered_keywords):
            if lowered in haystack:
                matches.append((keyword, title, link))
    return matches


def _find_keyword_matches(
    news: dict[str, Any], keywords: list[str]
) -> list[tuple[str, str, str]]:
    """Return (keyword, title, link) triples for news items matching watch keywords."""

    lowered_keywords = [keyword.lower() for keyword in keywords]
    matches: list[tuple[str, str, str]] = []
    for item in news.get("news", []):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", ""))
        summary = str(item.get("summary", ""))
        link = str(item.get("link", ""))
        haystack = f"{title} {summary}".lower()
        for keyword, lowered in zip(keywords, lowered_keywords):
            if lowered in haystack:
                matches.append((keyword, title, link))
    return matches


def run_portfolio_check(portfolio: dict[str, Any]) -> str:
    """Check every position in a portfolio and format a Telegram-ready digest."""

    lines = [f"Portfolio check: {portfolio.get('name', 'Portfolio')}", ""]
    any_alerts = False

    for position in portfolio.get("positions", []):
        ticker = position["ticker"]
        try:
            alerts = check_position(position)
        except Exception as exc:  # keep going even if one ticker fails
            alerts = [f"Error checking {ticker}: {exc}"]

        if alerts:
            any_alerts = True
            lines.append(f"{ticker}:")
            for alert in alerts:
                lines.append(f"  - {alert}")
            lines.append("")

    if not any_alerts:
        lines.append("No thresholds were triggered.")

    lines.append("Not financial advice. Review before acting.")
    return "\n".join(lines).strip()


def send_telegram_message(
    text: str, bot_token: str | None = None, chat_id: str | None = None, timeout: int = 10
) -> dict[str, Any]:
    """Send a portfolio digest through the Telegram adapter."""
    from .telegram import send_telegram_message as send_message

    return send_message(text, bot_token, chat_id, timeout)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a simple portfolio alert check.")
    parser.add_argument(
        "--portfolio",
        help="Portfolio JSON file. Defaults to PORTFOLIO_JSON, PORTFOLIO_PATH, or the example.",
    )
    parser.add_argument(
        "--send-telegram",
        action="store_true",
        help="Send the digest to Telegram (requires TELEGRAM_BOT_TOKEN/CHAT_ID).",
    )
    return parser


def main() -> None:
    from .telegram import TelegramAPIError, redact_provider_keys

    args = _build_arg_parser().parse_args()
    try:
        digest = run_portfolio_check(load_configured_portfolio(args.portfolio))
        if args.send_telegram:
            send_telegram_message(digest)
        print(redact_provider_keys(digest))
    except (ValueError, TelegramAPIError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
