---
name: polymarket
description: Look up open Polymarket questions about stocks or a stock portfolio, ranked by trading volume, with current market-implied probabilities and recent probability history.
---

# Polymarket stock markets

Run the stock-scoring project's read-only report from the repository root. The public Polymarket endpoints require no credentials.

```bash
uv run --no-sync python -m stocks_agent.polymarket_report NVDA GOOGL --limit 5 --history 1w
uv run --no-sync python -m stocks_agent.polymarket_report --portfolio examples/portfolio.json --history 1m
```

Use `--json` for timestamped outcome histories, `--history 1d|1w|1m` to set the window, and `--company-name "Common Name"` for a single ticker if its company name is ambiguous or unavailable. A portfolio file uses `positions[].ticker` and can specify `positions[].company_name`.

For each stock, show the exact question and link, 24-hour and lifetime USD volume, current implied probabilities, and changes in percentage points over the available history. Include the requested history window and snapshot time. For each change, show the actual elapsed time between the first and last observations for that outcome, for example `Yes history vs. 62h 47m earlier`. Use `history_elapsed_seconds` from JSON when summarizing the results. Use the timestamps to explain major changes or show a chart when asked. Report empty results and partial-data warnings as returned. Rankings cover the search results inspected.
