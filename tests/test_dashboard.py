"""Optional dashboard smoke test; normal tool tests need no visual dependencies."""

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('streamlit') and importlib.util.find_spec('plotly'), 'Install the dashboard extra')
class DashboardTest(unittest.TestCase):
    def test_activity_views_and_verified_buy_history(self):
        from streamlit.testing.v1 import AppTest
        from test_portfolio import PortfolioTest
        from stocks_agent.portfolio import _parse_activity_pages
        statement = _parse_activity_pages([PortfolioTest().activity_fixture()[0].replace('CLOSED', 'VOO')])
        prices = {'benchmark': '^GSPC', 'prices': [
            {'date': '2024-03-01', 'prices': {'NEW': 91, '^GSPC': 100}},
            {'date': '2024-04-01', 'prices': {'NEW': 100, '^GSPC': 110}},
        ]}
        with (
            patch('stocks_agent.dashboard.latest_activity_statement', return_value=statement),
            patch('stocks_agent.dashboard.latest_snapshot', return_value=None),
            patch('stocks_agent.dashboard.get_daily_close_series', return_value=prices),
        ):
            app = AppTest.from_string("from stocks_agent.dashboard import show_activity_portfolio\nshow_activity_portfolio('2024-04-01')").run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.tabs), 0)
            self.assertEqual(app.sidebar.radio[0].options,
                ['Unrealised · current holdings', 'Realised · sales', 'Income & fees', 'NAV reconciliation', 'Trade log'])
            self.assertEqual(app.metric[0].value, '$+220.00')
            app.selectbox[0].set_value('Sector').run(timeout=15)
            next(radio for radio in app.radio if radio.label == 'Current positions shown').set_value('Losses only').run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            next(button for button in app.button if button.label == 'Build history from verified buys').click().run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.slider), 1)
            app.sidebar.radio[0].set_value('Realised · sales').run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertTrue(any('Stock sales' in item.value for item in app.markdown))
            self.assertEqual(len(app.selectbox), 0)
            next(radio for radio in app.radio if radio.label == 'Realised sales included').set_value('Exclude VOO').run(timeout=15)
            self.assertEqual(app.metric[0].value, '$+200.00')
            self.assertTrue(any('VOO realised P&L excluded' in item.value for item in app.caption))
            app.sidebar.radio[0].set_value('Income & fees').run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertTrue(any(metric.label == 'Stock lending earned / accrued during report' for metric in app.metric))
            app.sidebar.radio[0].set_value('NAV reconciliation').run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertTrue(any(metric.label == 'NAV increase excluding net deposits' for metric in app.metric))
            app.sidebar.radio[0].set_value('Realised · sales').run(timeout=15)
            self.assertEqual(app.metric[0].value, '$+200.00')
            app.sidebar.radio[0].set_value('Unrealised · current holdings').run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.selectbox), 1)
            app.sidebar.radio[0].set_value('Trade log').run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.dataframe[0].value), 4)
            app.selectbox[0].set_value('PART').run(timeout=15)
            next(r for r in app.radio if r.label == 'Trade side').set_value('Sell').run(timeout=15)
            self.assertEqual(app.dataframe[0].value['Ticker'].tolist(), ['PART'])
            self.assertEqual(app.dataframe[0].value['Side'].tolist(), ['Sell'])

    def test_replay_form_builds_and_switches_units(self):
        from streamlit.testing.v1 import AppTest
        prices = {'benchmark': '^GSPC', 'prices': [
            {'date': '2024-03-01', 'prices': {'TEST': 100, '^GSPC': 100}},
            {'date': '2024-03-04', 'prices': {'TEST': 105, '^GSPC': 102}},
        ]}
        source = '''
from stocks_agent.dashboard import show_gap_replay
show_gap_replay({'as_of': '2024-04-01', 'base_currency': 'USD',
    'holdings': [{'symbol': 'TEST', 'quantity': '10', 'currency': 'USD', 'side': 'LONG'}], 'cash': []})
'''
        with patch('stocks_agent.dashboard.get_daily_close_series', return_value=prices):
            app = AppTest.from_string(source).run(timeout=15)
            app.button[0].click().run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.get('plotly_chart')), 3)
            app.radio[0].set_value('Percentage points').run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.get('plotly_chart')), 3)
            app.radio[1].set_value('Absolute growth').run(timeout=15)
            app.radio[2].set_value('Negative only').run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.get('plotly_chart')), 1)
            app.radio[2].set_value('Neutral only').run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.get('plotly_chart')), 1)

    def test_neutral_is_disjoint_and_reconciles_with_top_groups(self):
        from stocks_agent.charts import portfolio_gap_figure
        from stocks_agent.portfolio import partition_replay_contributors
        replay = {'starting_capital': 1000, 'daily': [
            {'date': '2024-01-01', 'components': {'A': -4, 'B': 5, 'C': -2, 'D': 1, 'E': 0}},
            {'date': '2024-01-02', 'components': {'A': 50, 'B': -30, 'C': 10, 'D': -5, 'E': 0}},
        ]}
        groups = partition_replay_contributors(replay, 1)
        self.assertEqual(groups, {'Positive': ['A'], 'Negative': ['B'], 'Neutral': ['C', 'D', 'E']})
        figures = [portfolio_gap_figure(replay, 1, cohort=cohort, include_remainder=False)
                   for cohort in ['Positive', 'Negative', 'Neutral']]
        for i, row in enumerate(replay['daily']):
            self.assertEqual(sum(figure.data[-1].y[i] for figure in figures), sum(row['components'].values()))
        labels = [trace.name for trace in figures[-1].data if trace.showlegend]
        self.assertEqual(labels, ['C', 'D', 'E'])
        self.assertNotIn('Other holdings', labels)

    def test_stack_retains_other_and_negative_contributors(self):
        from stocks_agent.charts import portfolio_gap_figure
        replay = {'starting_capital': 1000, 'daily': [
            {'date': '2024-01-01', 'components': {'A': 0, 'B': 0, 'C': 0}, 'net_gap': 0},
            {'date': '2024-01-02', 'components': {'A': 50, 'B': -30, 'C': 10}, 'net_gap': 30},
        ]}
        figure = portfolio_gap_figure(replay, top_n=1)
        self.assertEqual([trace.name for trace in figure.data if trace.showlegend], ['A', 'Other holdings'])
        self.assertAlmostEqual(sum(trace.y[-1] for trace in figure.data[:-1]), 30)
        self.assertEqual(figure.data[-1].y[-1], 30)
        self.assertEqual(portfolio_gap_figure(replay, 1, 'Percentage points').data[-1].y[-1], 3)

    def test_positive_and_negative_groups_reconcile_and_change_with_basis(self):
        from stocks_agent.charts import portfolio_gap_figure
        replay = {'starting_capital': 1000, 'daily': [
            {'date': '2024-01-01', 'components': {'A': 0, 'B': 0, 'C': 0},
             'absolute_components': {'A': 0, 'B': 0, 'C': 0}},
            {'date': '2024-01-02', 'components': {'A': 50, 'B': -30, 'C': 10},
             'absolute_components': {'A': -10, 'B': -40, 'C': 20}},
        ]}
        positive = portfolio_gap_figure(replay, 1, cohort='Positive')
        negative = portfolio_gap_figure(replay, 1, cohort='Negative')
        self.assertEqual(positive.data[-1].y[-1], 60)
        self.assertEqual(negative.data[-1].y[-1], -30)
        self.assertEqual(positive.data[-1].y[-1] + negative.data[-1].y[-1], 30)
        self.assertEqual([t.name for t in positive.data if t.showlegend], ['A', 'Other holdings'])
        absolute = portfolio_gap_figure(replay, 1, basis='Absolute growth', cohort='Positive')
        self.assertEqual([t.name for t in absolute.data if t.showlegend], ['C'])
        self.assertEqual(absolute.data[-1].y[-1], 20)

    def setUp(self):
        import streamlit as st
        st.cache_data.clear()

    def test_market_page_and_comparison_form(self):
        from streamlit.testing.v1 import AppTest
        day = {
            'date': '2024-02-23', 'close': 100, 'return_pct': -2, 'percentile': 5,
            'sample_size': 100, 'equal_or_worse_count': 5, 'baseline_start': '2023-02-23',
            'baseline_end': '2024-02-22', 'status': 'historical',
        }
        report = {
            'ticker': '^GSPC', 'days': [day], 'distribution': [{'return_pct': -1}, {'return_pct': 1}],
            'warnings': [], 'fetched_at': '2024-02-24T10:00:00+00:00',
            'source_url': 'https://finance.yahoo.com/quote/%5EGSPC/history/',
        }
        stock = {
            'ticker': 'TEST', 'return_pct': -3, 'vs_index_pp': -1, 'beta': 2, 'correlation': .8,
            'expected_return_pct': -4, 'vs_beta_pp': 1, 'residual_z': 1, 'sample_size': 100,
            'mean_daily_residual_pct': .1,
        }
        comparison = {
            'date': '2024-02-23', 'benchmark_return_pct': -2, 'benchmark_z': -2,
            'status': 'historical', 'fetched_at': report['fetched_at'], 'errors': [], 'stocks': [stock],
            'window_sessions': 30, 'aggregation': 'cumulative', 'period_start': '2024-01-12',
        }
        app_file = Path(__file__).resolve().parents[1] / 'stocks_agent' / 'dashboard.py'
        with (
            patch('stocks_agent.portfolio.latest_snapshot', return_value=None),
            patch('stocks_agent.portfolio.latest_activity_statement', return_value=None),
            patch('stocks_agent.tools.get_market_daily_gauge', return_value=report),
            patch('stocks_agent.tools.get_stock_market_comparison', return_value=comparison) as provider,
        ):
            app = AppTest.from_file(str(app_file)).run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.get('plotly_chart')), 3)
            app.text_input[0].set_value('TEST')
            next(button for button in app.button if button.label == 'Compare stocks').click()
            app.run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.get('plotly_chart')), 4)
            self.assertTrue(any('Mean daily residual (%)' in table.value.columns for table in app.dataframe))
            next(radio for radio in app.radio if radio.label == 'Return view').set_value('30-session average').run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(provider.call_args.kwargs['aggregation'], 'average_daily')
            self.assertEqual(provider.call_args.kwargs['window_sessions'], 30)
            next(radio for radio in app.radio if radio.label == 'Return view').set_value('Latest session').run(timeout=15)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(provider.call_args.kwargs['window_sessions'], 1)

    def test_provider_failure_is_shown_without_a_traceback(self):
        from streamlit.testing.v1 import AppTest
        app_file = Path(__file__).resolve().parents[1] / 'stocks_agent' / 'dashboard.py'
        with (
            patch('stocks_agent.portfolio.latest_snapshot', return_value=None),
            patch('stocks_agent.portfolio.latest_activity_statement', return_value=None),
            patch('stocks_agent.tools.get_market_daily_gauge', return_value={'error': 'Provider unavailable'}),
        ):
            app = AppTest.from_file(str(app_file)).run(timeout=15)
        self.assertEqual(len(app.exception), 0)
        self.assertIn('Provider unavailable', app.error[0].value)
