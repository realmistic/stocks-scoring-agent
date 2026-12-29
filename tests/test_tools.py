"""Check market data tools without calling providers."""

import os
import unittest
from unittest.mock import Mock, patch
from datetime import date, datetime, timedelta, timezone

import pandas as pd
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


class DailyGaugeTest(unittest.TestCase):
    def test_ties_extremes_and_no_future_observations(self):
        dates = pd.bdate_range('2024-01-01', periods=25, tz='America/New_York')
        frame = pd.DataFrame({'Close': [100.0] * 25}, index=dates)
        cutoff = dates[-2].date()
        frame.iloc[-1, 0] = 200  # Future information must not enter the score.
        for price, percentile in [(100, 100), (99, 0), (101, 100)]:
            frame.iloc[-2, 0] = price
            report = tools._daily_return_gauge(frame, 1, 1, cutoff, cutoff, True)
            day = report['days'][0]
            self.assertEqual(day['percentile'], percentile)
            self.assertEqual(day['sample_size'], 22)
            self.assertEqual(day['baseline_end'], dates[-3].date().isoformat())
            self.assertEqual(day['status'], 'provisional')
            self.assertEqual(len(report['distribution']), 22)

    def test_weekend_and_missing_closes_do_not_invent_daily_returns(self):
        dates = pd.bdate_range('2024-01-01', periods=35)
        frame = pd.DataFrame({'Close': [100.0] * 35}, index=dates)
        frame.iloc[-3, 0] = float('nan')
        frame.iloc[-2, 0] = 50
        frame.iloc[-1, 0] = 51
        weekend = dates[-1].date().replace(day=18)  # Sunday 18 February 2024.
        report = tools._daily_return_gauge(frame, 3, 1, weekend, date(2024, 2, 20), False)
        self.assertAlmostEqual(report['days'][-1]['return_pct'], 2)
        self.assertNotIn(dates[-2].date().isoformat(), [row['date'] for row in report['days']])
        self.assertTrue(report['warnings'])
        self.assertNotIn('distribution', report)

    def test_provider_contract_and_input_validation(self):
        dates = pd.bdate_range('2024-01-01', periods=40)
        frame = pd.DataFrame({'Close': [100.0] * 40}, index=dates)
        with patch.object(tools.yf, 'Ticker') as ticker:
            ticker.return_value.history.return_value = frame
            report = tools.get_market_daily_gauge(as_of='2024-02-23')
            self.assertEqual(len(report['days']), 7)
            self.assertFalse(ticker.return_value.history.call_args.kwargs['auto_adjust'])
            self.assertEqual(ticker.return_value.history.call_args.kwargs['end'], '2024-02-24')
            ticker.reset_mock()
            for kwargs in [{'sessions': 0}, {'history_years': True}, {'as_of': '2024-02-30'}, {'as_of': '2999-01-01'}]:
                self.assertIn('error', tools.get_market_daily_gauge(**kwargs))
            ticker.assert_not_called()


class StockMarketComparisonTest(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range('2024-01-01', periods=121)
        self.market = pd.Series([-2., -1., 0., 1., 2.] * 24 + [-2.], index=self.dates)
        noise = pd.Series([.2, -.4, .4, -.4, .2] * 24 + [0.], index=self.dates)
        self.stock = 2 * self.market + noise
        self.stock.iloc[-1] = -3

    def test_red_stock_can_trail_index_but_beat_beta_expectation(self):
        result = tools._stock_market_comparison(self.stock, self.market, self.dates[-1], 120)
        self.assertAlmostEqual(result['beta'], 2)
        self.assertAlmostEqual(result['alpha_daily_pct'], 0)
        self.assertAlmostEqual(result['expected_return_pct'], -4)
        self.assertAlmostEqual(result['vs_index_pp'], -1)
        self.assertAlmostEqual(result['vs_beta_pp'], 1)
        sigma = (sum(value * value for value in [.2, -.4, .4, -.4, .2]) * 24 / 118) ** .5
        self.assertAlmostEqual(result['residual_z'], 1 / sigma)
        self.assertEqual(result['sample_size'], 120)
        self.assertEqual(result['baseline_end'], self.dates[-2].date().isoformat())

    def test_future_data_cannot_change_beta_or_residual(self):
        session = self.dates[-1]
        expected = tools._stock_market_comparison(self.stock, self.market, session, 120)
        future = session + pd.Timedelta(days=1)
        self.stock.loc[future] = 500
        self.market.loc[future] = -500
        self.assertEqual(tools._stock_market_comparison(self.stock, self.market, session, 120), expected)

    def test_stale_short_and_degenerate_histories(self):
        session = self.dates[-1]
        self.assertIn('error', tools._stock_market_comparison(self.stock.iloc[:-1], self.market, session, 120))
        self.assertIn('error', tools._stock_market_comparison(self.stock.tail(20), self.market, session, 120))
        self.assertIn('error', tools._stock_market_comparison(self.stock, self.market * 0, session, 120))
        result = tools._stock_market_comparison(self.market * 2, self.market, session, 120)
        self.assertIsNone(result['residual_z'])

    def test_download_alignment_and_partial_failures(self):
        # First close anchors the previous close; subsequent changes yield known returns.
        dates = pd.bdate_range('2023-12-29', periods=122)
        closes = pd.DataFrame({
            '^GSPC': [100.] + (100 * (1 + self.market / 100).cumprod()).tolist(),
            'TEST': [100.] + (100 * (1 + self.stock / 100).cumprod()).tolist(),
            'MISSING': [float('nan')] * 122,
        }, index=dates)
        data = pd.concat({'Close': closes}, axis=1)
        with patch.object(tools.yf, 'download', return_value=data):
            result = tools.get_stock_market_comparison(['TEST', 'MISSING'], as_of=str(dates[-1].date()), lookback_sessions=120)
        self.assertEqual(len(result['stocks']), 1)
        self.assertAlmostEqual(result['stocks'][0]['vs_beta_pp'], 1)
        self.assertEqual(result['errors'][0]['ticker'], 'MISSING')
        self.assertEqual(result['date'], dates[-1].date().isoformat())

    def test_period_compounds_returns_and_fits_before_the_whole_window(self):
        sessions = self.dates[-30:]
        result = tools._stock_period_comparison(self.stock, self.market, sessions, 90)
        self.assertEqual(result['baseline_end'], self.dates[-31].date().isoformat())
        self.assertAlmostEqual(result['return_pct'], ((1 + self.stock.reindex(sessions) / 100).prod() - 1) * 100)
        expected = result['alpha_daily_pct'] + result['beta'] * self.market.reindex(sessions)
        self.assertAlmostEqual(result['expected_return_pct'], ((1 + expected / 100).prod() - 1) * 100)
        self.assertIsNone(result['residual_z'])
        self.assertEqual(len(result['daily']), 30)
        self.stock.loc[sessions[-1] + pd.Timedelta(days=1)] = 900
        self.assertEqual(tools._stock_period_comparison(self.stock, self.market, sessions, 90), result)

    def test_average_daily_is_not_cumulative_divided_by_sessions(self):
        sessions = self.dates[-30:]
        mean = tools._stock_period_comparison(self.stock, self.market, sessions, 90, 'average_daily')
        cumulative = tools._stock_period_comparison(self.stock, self.market, sessions, 90)
        self.assertAlmostEqual(mean['return_pct'], self.stock.reindex(sessions).mean())
        self.assertNotAlmostEqual(mean['return_pct'], cumulative['return_pct'] / 30)
        self.stock.loc[sessions[10]] = float('nan')
        self.assertIn('error', tools._stock_period_comparison(self.stock, self.market, sessions, 90))

    def test_period_provider_includes_the_anchor_and_daily_model_predictions(self):
        dates = pd.bdate_range('2023-12-29', periods=122)
        closes = pd.DataFrame({'^GSPC': [100.] + (100 * (1 + self.market / 100).cumprod()).tolist(),
                               'TEST': [100.] + (100 * (1 + self.stock / 100).cumprod()).tolist()}, index=dates)
        with patch.object(tools.yf, 'download', return_value=pd.concat({'Close': closes}, axis=1)):
            result = tools.get_stock_market_comparison(['TEST'], as_of=str(dates[-1].date()), lookback_sessions=90, window_sessions=30)
        self.assertEqual(result['period_start'], dates[-31].date().isoformat())
        self.assertEqual(result['stocks'][0]['start_close'], closes['TEST'].iloc[-31])
        self.assertEqual(len(result['benchmark_daily']), 30)
        self.assertTrue(all('close' in day for day in result['stocks'][0]['daily']))
        with patch.object(tools.yf, 'download') as download:
            self.assertIn('error', tools.get_stock_market_comparison(['TEST'], window_sessions=0))
            self.assertIn('error', tools.get_stock_market_comparison(['TEST'], aggregation='invalid'))
            download.assert_not_called()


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
