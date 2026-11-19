"""Tests for the simple portfolio threshold alert (stocks_agent.portfolio_alert).

Covers: PE-ratio and price-drop threshold checks, the three-tier watch-keyword
news fallback chain (yfinance -> Polygon index -> Reddit/Grok), and the
Telegram-ready digest formatting.
"""

import os
import unittest
from unittest.mock import patch

from stocks_agent.portfolio_alert import check_position, load_configured_portfolio, run_portfolio_check


class PortfolioAlertTest(unittest.TestCase):
    def test_workflow_portfolio_can_be_loaded_from_an_environment_secret(self):
        with patch.dict(os.environ, {"PORTFOLIO_JSON": '{"positions":[{"ticker":"NVDA"}]}'}):
            self.assertEqual(load_configured_portfolio()["positions"][0]["ticker"], "NVDA")
        with patch.dict(os.environ, {"PORTFOLIO_JSON": '{"positions":[]}'}):
            with self.assertRaises(ValueError):
                load_configured_portfolio()

    def test_check_position_flags_high_pe(self) -> None:
        """A PE ratio above the configured max_pe_ratio produces one alert."""
        position = {"ticker": "NVDA", "max_pe_ratio": 50}

        with patch(
            "stocks_agent.portfolio_alert.get_company_info_basic",
            return_value={"ticker": "NVDA", "pe_ratio": 86.2},
        ), patch(
            "stocks_agent.portfolio_alert.get_historical_prices",
            return_value={"ticker": "NVDA"},
        ):
            alerts = check_position(position)

        self.assertEqual(len(alerts), 1)
        self.assertIn("PE ratio", alerts[0])

    def test_check_position_flags_price_drop(self) -> None:
        """A price drop beyond max_distance_from_high_pct produces one alert."""
        position = {"ticker": "NVDA", "max_distance_from_high_pct": -10}

        with patch(
            "stocks_agent.portfolio_alert.get_company_info_basic",
            return_value={"ticker": "NVDA"},
        ), patch(
            "stocks_agent.portfolio_alert.get_historical_prices",
            return_value={"ticker": "NVDA", "distance_from_high_pct": -16.5},
        ):
            alerts = check_position(position)

        self.assertEqual(len(alerts), 1)
        self.assertIn("below its 6-month high", alerts[0])

    def test_check_position_flags_watch_keyword(self) -> None:
        """yfinance news matching a watch keyword produces an alert with its link."""
        position = {"ticker": "NVDA", "watch_keywords": ["export restriction"]}

        with patch(
            "stocks_agent.portfolio_alert.get_company_info_basic",
            return_value={"ticker": "NVDA"},
        ), patch(
            "stocks_agent.portfolio_alert.get_historical_prices",
            return_value={"ticker": "NVDA"},
        ), patch(
            "stocks_agent.portfolio_alert.get_ticker_news",
            return_value={
                "news": [
                    {
                        "title": "New export restriction announced",
                        "summary": "",
                        "link": "https://example.com/news/1",
                    }
                ]
            },
        ):
            alerts = check_position(position)

        self.assertEqual(len(alerts), 1)
        self.assertIn("export restriction", alerts[0])
        self.assertIn("https://example.com/news/1", alerts[0])

    def test_check_position_falls_back_to_polygon_when_news_fails(self) -> None:
        """When yfinance news raises, Polygon's indexed-article search is used instead."""
        position = {"ticker": "NVDA", "watch_keywords": ["export restriction"]}

        with patch(
            "stocks_agent.portfolio_alert.get_company_info_basic",
            return_value={"ticker": "NVDA"},
        ), patch(
            "stocks_agent.portfolio_alert.get_historical_prices",
            return_value={"ticker": "NVDA"},
        ), patch(
            "stocks_agent.portfolio_alert.get_ticker_news",
            side_effect=RuntimeError("Yahoo is down"),
        ), patch(
            "stocks_agent.portfolio_alert.search_news_by_ticker",
            return_value={
                "ticker": "NVDA",
                "count": 1,
                "data": [
                    {
                        "title": "New export restriction announced",
                        "description": "",
                        "article_url": "https://example.com/news/2",
                    }
                ],
            },
        ):
            alerts = check_position(position)

        self.assertEqual(len(alerts), 1)
        self.assertIn("export restriction", alerts[0])
        self.assertIn("https://example.com/news/2", alerts[0])

    def test_check_position_falls_back_to_reddit_when_news_and_polygon_fail(
        self,
    ) -> None:
        """When both yfinance news and Polygon fail, Reddit (via Grok) is the last resort."""
        position = {"ticker": "NVDA", "watch_keywords": ["export restriction"]}

        with patch(
            "stocks_agent.portfolio_alert.get_company_info_basic",
            return_value={"ticker": "NVDA"},
        ), patch(
            "stocks_agent.portfolio_alert.get_historical_prices",
            return_value={"ticker": "NVDA"},
        ), patch(
            "stocks_agent.portfolio_alert.get_ticker_news",
            side_effect=RuntimeError("Yahoo is down"),
        ), patch(
            "stocks_agent.portfolio_alert.search_news_by_ticker",
            return_value={"ticker": "NVDA", "error": "POLYGON_API_KEY not found"},
        ), patch(
            "stocks_agent.portfolio_alert.get_reddit_discussions_by_impact",
            return_value={
                "success": True,
                "response": "Big thread about new export restriction news today.",
            },
        ):
            alerts = check_position(position)

        self.assertEqual(len(alerts), 1)
        self.assertIn("Reddit discussion mentions watch keyword", alerts[0])
        self.assertIn("export restriction", alerts[0])

    def test_check_position_reports_when_all_news_sources_fail(self) -> None:
        """If news, Polygon, and Reddit all fail, one combined error alert is returned."""
        position = {"ticker": "NVDA", "watch_keywords": ["export restriction"]}

        with patch(
            "stocks_agent.portfolio_alert.get_company_info_basic",
            return_value={"ticker": "NVDA"},
        ), patch(
            "stocks_agent.portfolio_alert.get_historical_prices",
            return_value={"ticker": "NVDA"},
        ), patch(
            "stocks_agent.portfolio_alert.get_ticker_news",
            side_effect=RuntimeError("Yahoo is down"),
        ), patch(
            "stocks_agent.portfolio_alert.search_news_by_ticker",
            return_value={"ticker": "NVDA", "error": "POLYGON_API_KEY not found"},
        ), patch(
            "stocks_agent.portfolio_alert.get_reddit_discussions_by_impact",
            return_value={"success": False, "error": "XAI_API_KEY not found"},
        ):
            alerts = check_position(position)

        self.assertEqual(len(alerts), 1)
        self.assertIn("Error checking news/keywords", alerts[0])
        self.assertIn("news:", alerts[0])
        self.assertIn("polygon:", alerts[0])
        self.assertIn("reddit:", alerts[0])

    def test_check_position_no_triggers(self) -> None:
        """When no thresholds are breached, check_position returns no alerts."""
        position = {"ticker": "NVDA", "max_pe_ratio": 100}

        with patch(
            "stocks_agent.portfolio_alert.get_company_info_basic",
            return_value={"ticker": "NVDA", "pe_ratio": 86.2},
        ), patch(
            "stocks_agent.portfolio_alert.get_historical_prices",
            return_value={"ticker": "NVDA", "distance_from_high_pct": -5},
        ):
            alerts = check_position(position)

        self.assertEqual(alerts, [])

    def test_run_portfolio_check_formats_digest(self) -> None:
        """The digest includes portfolio name, ticker header, alert text, and the disclaimer."""
        portfolio = {
            "name": "Test portfolio",
            "positions": [{"ticker": "NVDA", "max_pe_ratio": 50}],
        }

        with patch(
            "stocks_agent.portfolio_alert.get_company_info_basic",
            return_value={"ticker": "NVDA", "pe_ratio": 86.2},
        ), patch(
            "stocks_agent.portfolio_alert.get_historical_prices",
            return_value={"ticker": "NVDA"},
        ):
            digest = run_portfolio_check(portfolio)

        self.assertIn("Test portfolio", digest)
        self.assertIn("NVDA:", digest)
        self.assertIn("PE ratio", digest)
        self.assertIn("Not financial advice.", digest)

    def test_run_portfolio_check_no_alerts(self) -> None:
        """When no position triggers an alert, the digest says so explicitly."""
        portfolio = {
            "name": "Test portfolio",
            "positions": [{"ticker": "NVDA", "max_pe_ratio": 100}],
        }

        with patch(
            "stocks_agent.portfolio_alert.get_company_info_basic",
            return_value={"ticker": "NVDA", "pe_ratio": 86.2},
        ), patch(
            "stocks_agent.portfolio_alert.get_historical_prices",
            return_value={"ticker": "NVDA"},
        ):
            digest = run_portfolio_check(portfolio)

        self.assertIn("No thresholds were triggered.", digest)


if __name__ == "__main__":
    unittest.main()
