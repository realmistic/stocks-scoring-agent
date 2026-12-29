"""Check market data tools without calling providers."""

import unittest
from unittest.mock import patch
from datetime import date

import pandas as pd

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
