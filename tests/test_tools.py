"""Check market data tools without calling providers."""

import os
import unittest
from datetime import date, datetime, timedelta, timezone
from unittest.mock import Mock, patch

import requests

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


def assetfeed_get(mentions, sentiment, end):
    """Fake requests.get: one value per day, ending on the given date."""
    def get(url, params=None, headers=None, timeout=None):
        response = Mock()
        is_index = url.endswith("/get_market_index")
        values = sentiment if is_index else mentions
        series = []
        for offset, value in enumerate(values):
            day = (end - timedelta(days=len(values) - 1 - offset)).isoformat()
            if is_index:
                label = None if value is None else "Neutral"
                series.append({"day": day, "value": value, "label": label})
            else:
                series.append({"date": day, "value": value})
        response.json.return_value = {"success": True, "data": {"series": series}}
        return response
    return get


@patch.dict(os.environ, {"ASSETFEED_API_KEY": "test-key"})
class AssetFeedToolTest(unittest.TestCase):
    TUESDAY = date(2026, 3, 10)

    def run_tool(self, mentions, sentiment, end=TUESDAY):
        with patch.object(tools.requests, "get",
                          side_effect=assetfeed_get(mentions, sentiment, end)):
            return tools.get_assetfeed_sentiment("aapl")

    def test_requests_seven_days_and_reports_latest_day_received(self):
        end = datetime.now(timezone.utc).date() - timedelta(days=2)
        with patch.object(tools.requests, "get", side_effect=assetfeed_get(
                [100] * 7, [50] * 7, end)) as get:
            result = tools.get_assetfeed_sentiment(" aapl ")

        self.assertEqual(
            [call.kwargs["params"] for call in get.call_args_list],
            [{"class": "stock", "identifier": "AAPL", "days": 7, "kind": "mentions"},
             {"class": "stock", "identifier": "AAPL", "days": 7}],
        )
        for call in get.call_args_list:
            self.assertEqual(call.kwargs["headers"], {"Authorization": "Bearer test-key"})
        self.assertEqual(result["latest_date"], end.isoformat())
        self.assertEqual(len(result["daily"]), 7)

    def test_compares_latest_weekday_with_earlier_weekdays(self):
        # Wed, Thu, Fri, Sat, Sun, Mon, Tue
        result = self.run_tool([800, 1000, 1200, 200, 220, 900, 1800], [50] * 7)

        self.assertEqual(result["latest_mentions"], 1800)
        self.assertEqual(result["typical_mentions"], 950)
        self.assertEqual(result["mentions_vs_typical"], 1.89)
        self.assertEqual(result["comparison"], "median of 4 earlier weekdays")

    def test_weekend_drop_is_not_read_as_a_change(self):
        for offset in range(7):
            end = self.TUESDAY + timedelta(days=offset)
            days = [end - timedelta(days=6 - i) for i in range(7)]
            result = self.run_tool(
                [250 if day.weekday() >= 5 else 1000 for day in days], [50] * 7, end)
            with self.subTest(end=end.strftime("%A")):
                if end.weekday() >= 5:
                    self.assertIsNone(result["mentions_vs_typical"])
                    self.assertIn("Too few earlier weekend days", result["comparison"])
                else:
                    self.assertEqual(result["mentions_vs_typical"], 1.0)

    def test_null_sentiment_is_left_out_rather_than_counted_as_zero(self):
        result = self.run_tool([10] * 7, [40, 40, None, 60, 60, 50, None])

        self.assertEqual(result["average_sentiment"], 50.0)
        self.assertEqual(result["sentiment_days"], 5)
        self.assertIsNone(result["daily"][-1]["sentiment"])
        self.assertIsNone(result["daily"][2]["sentiment"])
        self.assertEqual(result["last_sentiment"],
                         {"date": "2026-03-09", "value": 50, "label": "Neutral"})

    def test_all_null_sentiment_has_no_average(self):
        result = self.run_tool([10] * 7, [None] * 7)

        self.assertIsNone(result["average_sentiment"])
        self.assertIsNone(result["last_sentiment"])

    def test_failed_index_request_keeps_mentions_and_warns(self):
        ok = assetfeed_get([10] * 7, [], self.TUESDAY)

        def get(url, **kwargs):
            if url.endswith("/get_market_index"):
                raise requests.HTTPError("422 Client Error")
            return ok(url, **kwargs)

        with patch.object(tools.requests, "get", side_effect=get):
            result = tools.get_assetfeed_sentiment("AAPL")

        self.assertEqual(result["latest_mentions"], 10)
        self.assertIsNone(result["average_sentiment"])
        self.assertIn("422", result["warnings"][0])

    def test_reports_error_when_nothing_arrives(self):
        with patch.object(tools.requests, "get",
                          side_effect=requests.ConnectionError("offline")):
            result = tools.get_assetfeed_sentiment("AAPL")

        self.assertIn("offline", result["error"])

    def test_reports_missing_key_without_calling_the_api(self):
        with patch.dict(os.environ, {"ASSETFEED_API_KEY": ""}), \
                patch.object(tools.requests, "get") as get:
            result = tools.get_assetfeed_sentiment("AAPL")

        self.assertEqual(result["error"], "ASSETFEED_API_KEY not found")
        get.assert_not_called()

    def run_refused(self, status, **kwargs):
        response = Mock(status_code=status)
        response.raise_for_status.side_effect = requests.HTTPError(
            f"{status} Client Error", response=response)
        with patch.object(tools.requests, "get", return_value=response):
            return tools.get_assetfeed_sentiment("AAPL", **kwargs)

    def test_rejected_key_is_named_in_the_error(self):
        for status in (401, 403):
            with self.subTest(status=status):
                error = self.run_refused(status)["error"]
                self.assertIn(f"HTTP {status}", error)
                self.assertIn("Check ASSETFEED_API_KEY", error)

    def test_used_up_limit_is_named_in_the_error(self):
        for status in (402, 429):
            with self.subTest(status=status):
                error = self.run_refused(status)["error"]
                self.assertIn("request limit", error)
                self.assertIn(f"HTTP {status}", error)

    def test_longer_window_can_be_asked_for(self):
        with patch.object(tools.requests, "get", side_effect=assetfeed_get(
                [10] * 30, [50] * 30, self.TUESDAY)) as get:
            result = tools.get_assetfeed_sentiment("AAPL", days=30)

        self.assertEqual({call.kwargs["params"]["days"] for call in get.call_args_list}, {30})
        self.assertEqual(result["days"], 30)
        self.assertEqual(len(result["daily"]), 30)

    def test_window_the_key_does_not_cover_says_to_ask_for_seven_days(self):
        error = self.run_refused(403, days=30)["error"]

        self.assertIn("days=7", error)

    def test_window_without_any_mentions_is_explained_instead_of_zeros(self):
        result = self.run_tool([0] * 7, [None] * 7)

        self.assertIn("no mentions", result["error"])
        self.assertNotIn("daily", result)

    def test_old_index_days_do_not_widen_the_window(self):
        def get(url, **kwargs):
            end = self.TUESDAY
            if url.endswith("/get_market_index"):
                end -= timedelta(days=20)
            return assetfeed_get([10] * 7, [50] * 7, end)(url, **kwargs)

        with patch.object(tools.requests, "get", side_effect=get):
            result = tools.get_assetfeed_sentiment("AAPL")

        self.assertEqual(len(result["daily"]), 7)

    def test_is_registered_for_the_agents(self):
        self.assertIn("get_assetfeed_sentiment",
                      [tool.name for tool in tools.AGENT_TOOLS])
