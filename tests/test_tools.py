"""Check market data tools without calling providers."""

import unittest
from unittest.mock import patch

from stocks_agent import tools


class NewsToolsTest(unittest.TestCase):
    def test_news_index_failure_reports_provider_error(self):
        with (
            patch.object(tools, "_news_index", None),
            patch.object(tools, "build_polygon_news_index",
                         return_value={"error": "POLYGON_API_KEY not found"}),
        ):
            for result in (
                tools.search_news_by_ticker("NVDA"),
                tools.search_news_by_query("earnings"),
            ):
                self.assertEqual(result["error"], "POLYGON_API_KEY not found")
