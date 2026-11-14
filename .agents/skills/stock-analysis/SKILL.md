---
name: stock-analysis
description: Discover and run the stocks-scoring-agent repository's Python tools. Use when asked what tools or agents this repo provides, or to run its stock fundamentals, earnings, prices, news, SEC filings, social sentiment, screeners, or portfolio checks.
---

# Stock analysis

Use [the tool catalog](references/tools.md) to route the request and check inputs and provider requirements. For open Polymarket questions, use [the Polymarket skill](../polymarket/SKILL.md).

Run commands from the repository root. Use `uv run --no-cache --no-sync python` when the project environment is already set up. Run `uv sync` if dependencies are missing. Use the environment already loaded for the project. If a tool needs a missing variable and the user has configured and approved direnv for this repo, run the command via `direnv exec .`. Report missing variable names without exposing values.

For a data lookup or screen, call the relevant Python function directly. For example:

```bash
uv run --no-cache --no-sync python - <<'PY'
from pprint import pprint
from stocks_agent import get_company_info_basic, get_historical_prices

pprint(get_company_info_basic("AAPL"))
pprint(get_historical_prices("AAPL", period="3mo", interval="1d"))
PY
```

For an inventory, inspect the current package exports and agent registrations using the catalog command. Include the portfolio and Polymarket report entry points when listing repo capabilities. For an explicit request to run a repo agent, use its class and method from the catalog.

Use the returned fields to answer the user's question. Cite the provider and any available dates or links. Call out missing fields, errors, or partial results when they affect the answer.
