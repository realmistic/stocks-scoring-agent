"""Check IBKR snapshot persistence independently of the delivery channel."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from stocks_agent.portfolio import format_portfolio, import_ibkr_pdf, latest_snapshot


class PortfolioTest(unittest.TestCase):
    def test_import_survives_restart_and_older_upload_keeps_latest_snapshot(self):
        snapshot = {
            "as_of": "2026-11-13", "period_start": "2026-01-01", "base_currency": "USD",
            "holdings": [], "performance": [], "trade_summary": [],
        }
        with TemporaryDirectory() as folder, (
            patch.dict(os.environ, {"PORTFOLIO_DB_PATH": str(Path(folder) / "portfolio.sqlite3")})
        ):
            with patch("stocks_agent.portfolio.parse_ibkr_pdf", side_effect=[
                snapshot, snapshot, dict(snapshot, as_of="2026-10-13"),
            ]):
                self.assertIn("Saved", import_ibkr_pdf(b"pdf"))
                self.assertIn("already saved", import_ibkr_pdf(b"pdf"))
                self.assertIn("2026-10-13", import_ibkr_pdf(b"pdf"))
            self.assertEqual(latest_snapshot()["as_of"], snapshot["as_of"])
            self.assertIn(snapshot["as_of"], format_portfolio("holdings"))
