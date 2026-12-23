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
