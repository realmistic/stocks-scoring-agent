# Repository tool catalog

Run this from the repository root to list public functions and classes with their signatures and show which functions the repo registers with its agents. This makes no data requests and needs no service credentials.

```bash
uv run --no-cache --no-sync python - <<'PY'
import inspect
import stocks_agent
from stocks_agent.tools import AGENT_TOOLS

for name in stocks_agent.__all__:
    obj = getattr(stocks_agent, name)
    summary = inspect.getdoc(obj) or ""
    print(f"{name}{inspect.signature(obj)}")
    if summary:
        print(f"  {summary.splitlines()[0]}")
print("\nFunctions registered with the repo agents")
print(", ".join(tool.name for tool in AGENT_TOOLS))
PY
```

## Direct Python tools

Import these functions from `stocks_agent`. Read the function signature or docstring before passing less common arguments.

| Task | Functions | Source and inputs |
| --- | --- | --- |
| Company fundamentals and valuation | `get_company_info_basic`, `get_company_info` | Yahoo Finance, with a ticker such as `AAPL`. The full result groups fields by topic. |
| EPS, earnings dates, surprises, and revisions | `get_eps_trend`, `get_earnings_dates`, `get_earnings_analysis` | Yahoo Finance, with a ticker. |
| Historical price summary and momentum | `get_historical_prices` | Yahoo Finance, with a ticker, `period`, and `interval`. Returns summary statistics. |
| Recent company headlines | `get_ticker_news` | Yahoo Finance, with a ticker and optional `limit`. |
| Search news by ticker or topic | `search_news_by_ticker`, `search_news_by_query` | Polygon, requires `POLYGON_API_KEY`. Ticker searches accept an optional additional query. Both accept `num_results`. |
| SEC filings | `get_sec_filing` | SEC EDGAR, requires `SEC_IDENTITY_EMAIL`. Use `filing_type="quarterly"` for 10-Q and `filing_type="annual"` for 10-K. Set `periods_ago=0` for the latest filing or `1` for the previous filing of that type. Capture the filing date and accession number, then extract relevant portions of `text`. |
| X and Reddit research | `get_twitter_posts_by_engagement`, `get_reddit_discussions_by_impact`, `get_social_sentiment` | xAI, requires `XAI_API_KEY`. Use a ticker and set `days_back` when recency matters. Check each requested platform for errors in the combined result. |
| Daily mention and sentiment totals | `get_assetfeed_sentiment` | AssetFeed, requires `ASSETFEED_API_KEY`. Use a stock or ETF ticker (`asset_class="etf"` for funds). Covers 7 days unless `days` is set, and the latest day can be the day before yesterday. Null values mean too few posts, not zero. |
| Company screening | `search_companies`, `get_top_value_companies`, `get_top_growth_companies` | CompaniesMarketCap, with filters for market cap (USD), P/E, dividend yield, operating margin, and country where supported. Pass dividend yields and operating margins as fractions, such as `0.02` for 2%. `search_companies` returns up to `limit` matches in dataset order. |
| Prediction markets | `get_polymarket_stock_markets` | Polymarket public APIs. See [the Polymarket skill](../../polymarket/SKILL.md) for ticker and portfolio commands and history fields. |

`stocks_agent.tools` also exposes `normalize_ticker`, `build_polygon_news_index`, `load_all_companies_databases`, and `get_available_columns`. The company database cache is in-process, so load the databases and inspect their columns within the same Python run. Use the engagement and impact tools for social research. The older `get_recent_x_posts` and `get_reddit_stock_discussions` remain callable in that module.

## Agents and reports

- `SimpleAgent().ask(question)` handles a single request. Reuse one `ConversationAgent()` instance across follow-ups to retain context.
- `StructuredAgent().analyze(ticker)` and `StructuredAgent().compare(tickers)` return a narrative and a dictionary. Use the keys in the returned dictionary.
- The OpenAI agents require `OPENAI_API_KEY` and register the SDK's `WebSearchTool` alongside the functions in `AGENT_TOOLS`.
- `FreeAgent().ask(question)` uses a running local Ollama service and a downloaded tool-capable model. `FreeAgent().get_status()` checks the service.
- The agent lookup methods are async. In a shell Python snippet, use `asyncio.run(SimpleAgent().ask("Compare AAPL and MSFT earnings trends"))` after importing `asyncio` and `SimpleAgent`.
- Run `uv run --no-cache --no-sync python -m stocks_agent.portfolio_alert --portfolio examples/portfolio.json` for the sample portfolio digest, or pass the user's portfolio file. Use `--send-telegram` only when the user requests delivery. Sending requires `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.
- Run `uv run --no-cache --no-sync python -m stocks_agent.polymarket_report --help` for the Polymarket report options.
