# 📈 Stock Analysis Agents

AI-powered institutional-grade stock analysis with SEC filings, social sentiment, and comprehensive market data. Built with OpenAI Agents SDK (gpt-5.4-mini).

## 🎯 Overview

Four intelligent agent types for different analysis needs:

- **SimpleAgent** - Stateless Q&A for quick lookups (OpenAI API)
- **ConversationAgent** - Memory-enabled multi-turn conversations with auto-ticker tracking (OpenAI API)
- **StructuredAgent** - Returns narrative + structured JSON (30 fields) using Pydantic Structured Outputs (OpenAI API)
- **FreeAgent** - Same functionality as SimpleAgent but uses free local Ollama models (Qwen, Llama, etc.)

Analysis tools cover fundamentals, SEC filings, social sentiment, earnings, news, screening, and Polymarket.

## ✨ Key Features

✅ **SEC Filing Analysis** - 10-K/10-Q with period comparisons  
✅ **Social Sentiment** - High-engagement Twitter/X and Reddit analysis  
✅ **Real-time Market Data** - Yahoo Finance integration  
✅ **EPS Trend Analysis** - Historical tracking with analyst revisions  
✅ **Comprehensive Earnings** - Estimates, revisions, growth projections  
✅ **Advanced Screening** - Value/growth company filters  
✅ **Structured Outputs** - 30-field Pydantic models for programmatic use  
✅ **Conversational Memory** - Context-aware follow-up questions  

## 🚀 Quick Start

```bash
# 1. Install dependencies
uv sync

# 2. Set up environment variables
cp .envrc.example .envrc
# Edit .envrc with your API keys:
#   - OPENAI_API_KEY (required)
#   - SEC_IDENTITY_EMAIL (required for SEC filings)
#   - POLYGON_API_KEY (optional)
direnv allow .

# 3. Activate and test
source .venv/bin/activate
python -c "from stocks_agent import SimpleAgent; print('✅ Ready!')"
```

## 🤖 Agents Usage

### SimpleAgent
Stateless - each query is independent.

```python
from stocks_agent import SimpleAgent

agent = SimpleAgent(model="gpt-5.4-mini")
response = await agent.ask("What's AAPL's PE ratio and recent SEC filings?")
```

### ConversationAgent
Maintains context across questions.

```python
from stocks_agent import ConversationAgent

agent = ConversationAgent(track_tickers=True)
await agent.ask("Analyze TSLA's latest 10-Q filing")
await agent.ask("What about social sentiment?")  # Auto-knows TSLA
await agent.ask("Compare to competitors")        # Still TSLA

agent.switch_to("AAPL")  # Switch ticker
agent.reset()            # Clear history
```

### StructuredAgent
Returns both text analysis AND structured data (30 fields).

```python
from stocks_agent import StructuredAgent

agent = StructuredAgent()
text, data = await agent.analyze('NVDA')

# Access structured fields
print(data['pe_ratio'])                  # 45.57
print(data['eps_trend_direction'])       # "improving"
print(data['valuation_level'])           # "expensive"
print(data['analyst_sentiment'])         # "improving"
print(data['social_sentiment'])          # "Bullish discussions..."
print(data['recommendation'])            # "buy"
print(data['confidence_score'])          # 8/10
```

### FreeAgent
Uses free local Ollama models instead of OpenAI API. No API costs!

```python
from stocks_agent import FreeAgent

# Setup (one-time)
# 1. Install Ollama: https://ollama.com/download
# 2. Pull model: `ollama pull qwen3:32b`  
# 3. Start Ollama: `ollama serve`

agent = FreeAgent(model='qwen3:32b')
response = await agent.ask("Analyze AAPL's valuation")

# Check status
print(agent.get_status())  # ✅ Connected to Ollama
print(agent.list_models()) # See recommended models
```

**Recommended Models:**
- `qwen3:32b` (best) - Excellent tool calling, requires 32GB+ RAM
- `qwen3:14b` (good) - Solid performance, requires 8GB+ RAM  
- `llama3.1:8b` (fast) - Lightweight, requires 4GB+ RAM

## Streamlit market dashboard

The separated contributor view places top positive and negative holdings side by side, then shows a full-width **Neutral contributors** chart underneath. Neutral contains every holding outside the top N winners and top N losers, including smaller positive, negative and zero contributors, with individual ticker labels. These three groups partition the portfolio without overlap; changing the top-N slider changes their membership. Neutral is a remainder category, not a statistical threshold. The **Neutral only** view and interactive HTML export support the same chart.

The sidebar date is the market viewing date and defaults to today in New York. Import timestamps and statement dates are shown separately. Holdings are assumed unchanged until reimport: Yahoo daily closes refresh their values and daily P&L without a new report each day. Reported TWR history is extended with dotted price-only estimates after the statement date, using constant quantities and cash. The benchmark extension uses price-index returns after the report's SPXTR total returns. Today’s daily bar is provisional. Reimport when holdings or quantities change; estimates exclude later trades, dividends, fees, FX and accrual changes. Reimporting also records the latest import timestamp without duplicating the snapshot.

Replay controls separate **positive and negative contributors** into two charts by default, with All/Positive only/Negative only alternatives. **Growth basis** switches between relative performance against the S&P 500 and absolute stock price growth. Classification uses the contribution at the selected end date, so cohort membership stays fixed across the chart. Each cohort has its own top-N selection, Other remainder and total line. Relative contribution can be positive while a stock is falling if it falls less than the benchmark. The actual reported-history view also shows the peak return gap, latest gap and change, with correctly rebased portfolio/index returns since the peak. **Replay from reported gap peak** selects that interval for the fixed-quantity scenario; it does not reconstruct actual historical trading attribution. The cumulative return gap is distinct from regression alpha.

The reported-history selector can show the portfolio-minus-SPXTR return gap in percentage points. **Stocks behind the gap** adds an interactive, explicitly hypothetical replay of the latest snapshot quantities. Choose dates, build the chart, select top contributors, switch USD/percentage points, zoom with the range slider, and toggle legend groups. Positive and negative contributions stack separately; the dark net line includes all holdings and the remainder is retained as Other. Each stock's dollar gap equals its fixed-quantity price P&L minus the index P&L on that stock's starting value. Cash's opportunity cost is also included. Ranking uses absolute contributions at the selected end date. This replay cannot attribute the actual historical return line because historical position sizes and executions are unavailable. It uses Yahoo Close and the S&P 500 price index, excluding dividends, fees, FX and cash flows; the reported history instead uses IBKR TWR and SPXTR total return.

Start the local dashboard from the repository root:

```bash
uv sync --extra dashboard
uv run --extra dashboard python -m streamlit run stocks_agent/dashboard.py
```

The first view shows the S&P 500 daily-return gauge, the last seven **trading sessions**, and a Plotly Express historical distribution. Choose the date, session count, and history window in the sidebar. The percentile is the share of earlier daily returns that were equal or worse: a 3% reading means a bottom-3% day in that sample. Each scored session uses only its preceding history. No normal distribution is assumed, and historical frequency is not a forecast. Today's New York daily bar is conservatively marked provisional, including after the close; Yahoo quotes can be delayed or revised. Weekends and missing data show the latest available date explicitly.

The stock comparison shows which stocks beat the index directly and which beat their **beta-adjusted expectation**. Choose cumulative returns (30 trading sessions by default, configurable), the arithmetic average of 30 daily returns, or the latest session. It fits `stock return = alpha + beta × index return` on the preceding 252 paired sessions by default, excluding the entire measurement window. Cumulative mode compounds daily actual/model returns; the mean daily percentage return is not cumulative return divided by 30. For example, with index −2%, beta 2, and alpha near zero, a stock falling 3% is 1 percentage point ahead of its expected −4% move. Single-session residual z divides that difference by the historical regression residual standard deviation. Multi-session views show mean daily residual instead of reusing a daily z. Correlation describes consistency of co-movement, while beta measures sensitivity.

Enter your US-listed USD tickers and select **Compare stocks**. Defaults come from USD stock/ETF positions in the saved local IBKR snapshot, then the configured alert portfolio, otherwise clearly labeled examples. This compares stock price returns, excluding dividends, FX, holding weights and short-position P&L. It does not calculate an aggregate portfolio beta. Missing, stale and short-history stocks are reported separately. These public market data views need no model API key. Data is cached for five minutes; **Refresh prices** reloads both views.

Bubble area shows current gross holding weight. A separate dollar contribution chart compares covered remaining positions with the S&P 500 or their beta models. Contributions use unchanged quantities over the measurement window or certified remaining buys entering on their actual dates. Holdings whose remaining lots cannot be established after intervening trades are excluded with explicit coverage. Sold shares and cash opportunity cost are excluded. New-buy index/model alternatives start at the purchase-date close. Average daily dollars equal cumulative window P&L divided by session count; percentage returns use arithmetic daily means. Dollar bars sum to the displayed covered-holdings total. Contributions divided by current estimated NAV are size comparisons, not historical TWR attribution.

Portfolio navigation stays in the initially open left sidebar while the main page scrolls. In **Realised · sales**, **All sales / Exclude VOO** filters the headline realised total, cumulative sale P&L curve and table together. NAV reconciliation retains the complete broker totals. Excluding VOO does not remove pre-year accrued gains in other tickers' realised cost-basis P&L.

Charts support zoom, hover, and the Plotly camera download. The export panel creates an offline interactive HTML snapshot or a PNG using Kaleido and a local Chrome/Chromium installation. Reusable data and chart functions are available from Python for future portfolio alerts and Telegram attachments; no automatic image delivery is enabled.

```python
from stocks_agent import get_market_daily_gauge, get_stock_market_comparison
from stocks_agent.charts import render_market_snapshot_png

report = get_market_daily_gauge(as_of="2026-11-19", include_distribution=True)
if not report.get("error"):
    png_bytes = render_market_snapshot_png(report)
comparison = get_stock_market_comparison(["NVDA", "AAPL"], as_of="2026-11-19")
```

Run the regression and optional dashboard smoke tests with `uv run --extra dashboard python -m unittest discover -s tests -v`. The standard test command also works without the dashboard extra and skips its UI checks. [Plotly image export](https://plotly.com/python/static-image-export/) · [Streamlit charts](https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart)

## Telegram and portfolio alerts

Preview replies locally from the repo root. The preview calls the same tools as the bot and prints the reply to the terminal.

```bash
uv run python -m stocks_agent.telegram --preview '/tools'
uv run python -m stocks_agent.telegram --preview '/polymarket NVDA'
uv run python -m stocks_agent.telegram --preview '/portfolio' --portfolio examples/portfolio.json
uv run python -m stocks_agent.telegram --interactive
uv run python -m stocks_agent.portfolio_alert --portfolio examples/portfolio.json
```

To try it in Telegram from your computer, create a bot with BotFather and send it `/start`. Set `TELEGRAM_BOT_TOKEN` and your numeric private `TELEGRAM_CHAT_ID` in your local environment, then run `uv run python -m stocks_agent.telegram`. If you need your chat ID, use Telegram's `getUpdates` with the bot token before starting the bot and read `message.chat.id` from your update. Run one polling process per bot token. For later hosting, run the same command as a persistent worker and configure those variables as runtime secrets. [Telegram bot setup](https://core.telegram.org/bots/tutorial) · [Receiving updates](https://core.telegram.org/bots/api#getupdates)

Send `/help` for commands and `/tools` for function signatures. `/tool` accepts a function name and JSON arguments. Plain questions and `/ask` use the SimpleAgent. `/chat` keeps context in memory until `/reset` or a restart. `/analyze` uses the StructuredAgent and returns its narrative. These three agents use `OPENAI_API_KEY`. `/local` uses the FreeAgent through a reachable Ollama service. Set `OLLAMA_MODEL` if you use a model other than `qwen3:32b`. Individual tools use their usual provider credentials.

Keep private portfolio configuration in a file outside the repo and set `PORTFOLIO_PATH`, or set `PORTFOLIO_JSON` to its contents. `--portfolio` selects an explicit file. The example portfolio is used when no portfolio is configured.

The [portfolio alert workflow](.github/workflows/portfolio-alert.yml) is set for **22:15 Europe/Dublin, Monday through Friday**, once the workflow is on the default branch. In GitHub Actions, add repository secrets named `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, and `PORTFOLIO_JSON`. Add `POLYGON_API_KEY` and `XAI_API_KEY` if you use those news fallbacks. A manual workflow run previews the example by default. Enable its `send_telegram` input to test delivery with your real config. [Workflow scheduling](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#onschedule)

## Import an IBKR portfolio

A detailed PortfolioAnalyst **daily CSV** can import holdings, cost basis, grouped trade totals, and actual daily portfolio and SPXTR returns. To also write the private configuration used by alerts:

```bash
uv run python -m stocks_agent.portfolio import /path/to/detailed-report.csv --config .portfolio/portfolio.json
```

The default alert config prefers `.portfolio/portfolio.json` when present; explicit `--portfolio`, `PORTFOLIO_PATH` and `PORTFOLIO_JSON` keep their precedence. Private imports remain under the ignored `.portfolio/` directory. The importer reconciles holdings plus the report's cash balance to ending NAV, skips subtotal rows, and safely reimports an identical report. Reports covering overlapping periods remain snapshots; their aggregated trade summaries are never added together as executions.

For dated trades, remaining cost basis, commissions, advisory fees and stock lending, import a full-period **USD Activity Statement PDF**:

```bash
uv run python -m stocks_agent.portfolio import-activity /path/to/activity.pdf --config .portfolio/portfolio.json
uv run python -m stocks_agent.portfolio trades
uv run python -m stocks_agent.portfolio holdings
```

Open **Portfolio → Trade log** to see dated buys and sales, filter by ticker and direction, and download the matching rows. The log uses the latest Activity Statement and shows its coverage and last trade date. For a year-to-date log, refresh with a full year-to-date statement including Trades and Open Positions. The holdings command uses the newer of the Activity and PortfolioAnalyst reports, preferring Activity on matching dates. Store reports and downloads under the ignored `.portfolio/` directory or outside the checkout. A fresh clone needs its own private import.

The dashboard separates broker-reported realised sale P&L (including partial sales of still-held stocks), current unrealised P&L, income/fees, and the NAV reconciliation. Current positions retain the remaining IBKR basis; subsequent dated Yahoo closes update their value under an unchanged-holdings assumption. Unrealised cuts include ticker, sector, asset class, gains/losses, size and purchase-date coverage. The Activity Statement date and import timestamp remain visible; reimport after trading or transfers.

Remaining buy dates are certified only for positions starting at zero with opening buys only, no corporate action, and quantity/basis matching the current position. Their optional stacked history starts each buy on its actual date and omits unresolved or sold positions. Relative mode compares each buy with investing its commission-inclusive cost at that purchase date's S&P 500 close, an explicit daily-close convention rather than an intraday benchmark fill. Carry-in and partially sold holdings need remaining open tax lots for complete acquisition-date attribution; no FIFO assumption is made. The separate fixed-holdings replay is an optional hypothetical scenario.

Realised period dollars and ending unrealised dollars are cost-basis measures, not a split of YTD TWR. Lending cash paid is a subset of interest; accrued lending is shown separately because payment timing differs. Commissions embedded in broker cost-basis P&L are not deducted again. The independent NAV bridge includes mark-to-market, deposits, income, fees and accrual changes. Imports check realised trade totals, unrealised position totals and NAV. PDF trade rows can aggregate partial fills: identical overlapping rows are deduplicated, but they are not broker execution IDs. Use an Activity Flex export with execution IDs for execution-level corrections or changing aggregation formats.

The dashboard shows actual reported portfolio TWR versus SPXTR and historical portfolio beta. For dates after the snapshot, it can also estimate price P&L using fixed snapshot quantities and previous-session Yahoo closes, compared with investing the same prior value in the S&P 500 price index. This requires complete USD price coverage. The scenario assumes no intervening trades and constant cash, excluding dividends, fees, FX, and changes in accruals. It is distinct from actual reported portfolio returns. PortfolioAnalyst's cash category can include accruals. Average cost in the JSON is reported cost basis divided by quantity, not an individual fill price. Execution dates and fills require a period Activity Statement or Flex export with Trades.

Send an Interactive Brokers PortfolioAnalyst PDF to the bot as a document in the configured private chat. Then ask for `/holdings` or `/pnl`. The PDF goes through Telegram when uploaded there. For a local import you can keep the PDF on your computer and use the same parser from the command line.

```bash
uv sync --locked
uv run python -m stocks_agent.portfolio import /path/to/statement.pdf
uv run python -m stocks_agent.portfolio holdings
uv run python -m stocks_agent.portfolio pnl
```

Use a PortfolioAnalyst PDF with **Open Position Summary** and **Performance by Symbol**. The import stores dated holdings, IBKR-reported realized and unrealized P&L by symbol, and grouped buy/sell totals when the Trade Summary is present. An execution-level Activity Flex export is needed to build a trade ledger and rank individual trades. [IBKR Trade Summary](https://ibkrguides.com/reportingreference/reportguide/tradesummary_pa.htm) · [Activity Flex Query](https://ibkrguides.com/reportingreference/reportguide/activity%20flex%20query%20reference.htm)

Each database holds one portfolio's history. The default path is `.portfolio/portfolio.sqlite3`, which Git ignores. Use `PORTFOLIO_DB_PATH` to select a different database. For a hosted worker, set it to a file on a persistent volume. The displayed portfolio is selected by the statement date. Reimporting the same snapshot is safe, and a corrected snapshot with the same date takes precedence for that date. The app stores the extracted tables locally and does not send them to a model.

## Polymarket stock questions

Ask the repo's `$polymarket` skill for the top open questions about a ticker or portfolio. You can also ask `SimpleAgent`, `ConversationAgent`, or `FreeAgent` to show a stock's Polymarket markets, or run the report directly.

```bash
uv run python -m stocks_agent.polymarket_report NVDA GOOGL --limit 5 --history 1w
uv run python -m stocks_agent.polymarket_report --portfolio examples/portfolio.json --history 1m
```

The report ranks matching questions by 24-hour USD trading volume within the search results. It shows lifetime volume, current market-implied probabilities, timestamped price history, changes in percentage points, and links to each market. Use `--json` for structured output, `--history 1d|1w|1m` to choose the window, or `--company-name` to supply the search name for a single ticker. A portfolio file can also set `company_name` per position. The public endpoints require no Polymarket credentials. [Search API](https://docs.polymarket.com/api-reference/search/search-markets-events-and-profiles) · [Price-history API](https://docs.polymarket.com/api-reference/markets/get-batch-prices-history)

```python
from stocks_agent import get_polymarket_stock_markets

report = get_polymarket_stock_markets("NVDA", company_name="Nvidia", limit=5)
```

## 🛠️ Available Tools

### 📊 Core Fundamentals (7 tools)
| Tool | Description |
|------|-------------|
| `get_company_info_basic` | Essential metrics (15 fields) |
| `get_company_info` | Comprehensive company data |
| `get_eps_trend` | EPS estimates across time periods |
| `get_earnings_dates` | Earnings calendar with surprises |
| `get_earnings_analysis` | Analyst estimates, revisions, growth projections |
| `get_historical_prices` | OHLCV data with momentum indicators |
| `get_market_daily_gauge` | Daily-return percentiles against earlier history |
| `get_stock_market_comparison` | Daily stock performance versus index and fitted beta |
| `get_ticker_news` | Latest news articles |

### 📋 SEC Filings (1 tool)
| Tool | Description |
|------|-------------|
| `get_sec_filing` | 10-K/10-Q filing text with period comparisons |

### 💬 Social Sentiment (4 tools)
| Tool | Description |
|------|-------------|
| `get_twitter_posts_by_engagement` | Viral Twitter/X posts sorted by engagement |
| `get_reddit_discussions_by_impact` | Reddit posts sorted by impact score |
| `get_social_sentiment` | Combined Twitter + Reddit analysis |
| `get_assetfeed_sentiment` | Daily mention totals and sentiment per ticker for the last 7 days by default, from [AssetFeed](https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=stocks-scoring-agent) (needs `ASSETFEED_API_KEY`) |

### 🔍 Search & Screening (6 tools)
| Tool | Description |
|------|-------------|
| `search_news_by_ticker` | Keyword-filtered news for ticker |
| `search_news_by_query` | General news search |
| `search_companies` | Advanced company filtering |
| `get_top_value_companies` | Value stock screener |
| `get_top_growth_companies` | Growth stock screener |
| `WebSearchTool` | General web search for context |

### Prediction markets

| Tool | Description |
|------|-------------|
| `get_polymarket_stock_markets` | Open stock-related Polymarket questions, volume, and outcome price history |

## 📊 Structured Output Models

### Production: StockAnalysisOutput (30 fields)
Used by `StructuredAgent` - comprehensive institutional analysis.

**Field Categories:**
- **Basic Info** (4): ticker, company_name, sector, industry
- **EPS & Earnings** (3): estimates, trend, surprise %
- **Valuation** (8): PE, forward PE, PEG, P/B, price, target, distance from highs/lows
- **Analyst Data** (4): count, revisions, sentiment, targets
- **Market Activity** (3): news count, sentiment score, social sentiment
- **Technical** (2): momentum, volatility
- **Investment Summary** (5): thesis, catalysts, risks, recommendation, confidence
- **Analysis** (1): comprehensive narrative

### Tutorial: SimpleStockAnalysis (15 fields)
Simpler version demonstrated in `notebooks/1_tools_and_sample_agents.ipynb`.

**Use StockAnalysisOutput for production, SimpleStockAnalysis for learning.**

## 📁 Project Structure

```
stocks-scoring-agent/
├── stocks_agent/
│   ├── tools.py              # Analysis tools and agent registration
│   ├── simple_agent.py       # Stateless agent (OpenAI)
│   ├── conversation_agent.py # Memory-enabled agent (OpenAI)
│   ├── structured_agent.py   # Structured output agent (OpenAI, 30 fields)
│   └── free_agent.py         # Local Ollama agent (Qwen, Llama, etc.)
├── notebooks/
│   ├── 0_api_endpoints_test_data.ipynb    # API testing
│   ├── 1_tools_and_sample_agents.ipynb    # Tool demos & tutorials
│   └── 2_testing_py_code.ipynb            # Agent testing
├── .envrc.example            # Environment template
├── pyproject.toml            # Dependencies
└── README.md
```

## 🔧 Setup Details

### Dependencies
Managed with `uv`. Key libraries:
- `openai-agents` - AI agent framework
- `yfinance` - Market data
- `edgar` - SEC filing access
- `pydantic` - Structured outputs
- `jupyter` - Notebook support

### Environment Variables
Required:
```bash
export OPENAI_API_KEY='your-openai-key'
export SEC_IDENTITY_EMAIL='your-email@example.com'  # For SEC API
```

Optional:
```bash
export XAI_API_KEY='your-xai-key'
export POLYGON_API_KEY='your-polygon-key'
export ASSETFEED_API_KEY='your-assetfeed-key'
```

### Jupyter Setup
```bash
source .venv/bin/activate
python -m ipykernel install --user --name=stocks-scoring-agent
# Then select "stocks-scoring-agent" kernel in VS Code
```

## 📚 Learning Path

1. **Start here:** `notebooks/1_tools_and_sample_agents.ipynb` - Learn tools & basic agents
2. **Test agents:** `notebooks/2_testing_py_code.ipynb` - Test production code
3. **Explore API:** `notebooks/0_api_endpoints_test_data.ipynb` - Raw API testing

## ⚠️ Disclaimer

**For research and educational purposes only.** Not financial advice. The author is not responsible for financial losses. Always conduct your own research and consult financial advisors before making investment decisions.

## 📄 License

See LICENSE file.
