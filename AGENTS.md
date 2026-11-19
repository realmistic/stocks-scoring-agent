# Repository architecture

- `notebooks/` contains experiments, examples, and exploratory checks. `tests/` contains automated regression tests. Keep reusable code in `stocks_agent/`.
- Define reusable stock and market data functions in `stocks_agent/tools.py`. Register agent-callable functions in `AGENT_TOOLS` there. Add a separate module only when it owns a distinct responsibility.
- Agents call those functions to answer questions and coordinate analysis. Keep provider logic in the tools and business rules in the domain that owns them.
- Portfolio is a separate domain. `stocks_agent/portfolio.py` owns IBKR snapshot import and persistence. `stocks_agent/portfolio_alert.py` owns watch rules. Keep holdings, trade history, P&L, and future chart data independent of the messaging channel.
- Use the Interactive Brokers Activity Statement or Activity Flex Query as the source for the future trade ledger. Design imports so overlapping reports can be reloaded without duplicating executions. Derive open lots, holdings, realized P&L, and trade rankings from the ledger. Use dated prices and FX for unrealized P&L. Account for starting positions, transfers, fees, and corporate actions, and reconcile against IBKR's Open Positions and Realized and Unrealized Performance sections.
- Telegram is a delivery channel for tool, agent, and portfolio results. Keep its transport and command routing in `stocks_agent/telegram.py`. The scheduled workflow calls the portfolio alert directly. A future Streamlit or Telegram chart should reuse portfolio calculations.
- Make features callable from Python and testable locally from the command line and Codex. Keep CLI commands and skills thin. Run the relevant unit tests with `uv run python -m unittest discover -s tests -v`.
- Prefer the fewest files that keep responsibilities clear. Extend existing files and functions before creating new ones. Keep secrets and private portfolio data in local configuration or deployment secrets.
