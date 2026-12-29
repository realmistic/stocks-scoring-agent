"""Check IBKR snapshot persistence independently of the delivery channel."""

import os
import csv
import sqlite3
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from stocks_agent.portfolio import (
    format_portfolio, import_ibkr_pdf, latest_snapshot, parse_ibkr_csv, import_ibkr_csv,
    portfolio_config, portfolio_return_summary, estimate_snapshot_day_pnl,
    portfolio_gap_replay,
    portfolio_gap_drawdown,
    portfolio_history_with_estimates,
    _parse_activity_pages, import_activity_statement, latest_activity_statement,
    activity_summary, current_position_analysis, current_open_lot_history, activity_portfolio_config,
    current_position_period_contributions, activity_trade_log,
)


class PortfolioTest(unittest.TestCase):
    def test_trade_log_keeps_partial_sales_and_omits_private_identifiers(self):
        statement = _parse_activity_pages(self.activity_fixture())
        rows = activity_trade_log(statement)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]['Time'], '2024-03-04 12:00:00')
        self.assertFalse({'account', 'row_id', 'page'} & rows[0].keys())
        self.assertEqual(len(activity_trade_log(statement, 'part')), 2)
        sale, = activity_trade_log(statement, 'PART', 'Sell')
        self.assertEqual((sale['Shares'], sale['Realised P&L']), ('10', '200'))
        self.assertEqual(activity_trade_log(statement, 'NEW', 'Sell'), [])

    def test_realized_voo_filter_updates_totals_curve_and_table_only(self):
        statement = _parse_activity_pages([self.activity_fixture()[0].replace('CLOSED', 'VOO')])
        all_sales = activity_summary(statement)
        filtered = activity_summary(statement, ['VOO'])
        self.assertEqual(filtered['realized_stocks'], 200)
        self.assertEqual(filtered['realized_all_assets'], 200)
        self.assertEqual(filtered['realized_daily'][-1]['cumulative_realized'], 200)
        self.assertNotIn('VOO', [row['symbol'] for row in filtered['realized_by_symbol']])
        self.assertEqual(filtered['excluded_realized_pnl'], 20)
        for field in ['unrealized_stocks', 'lending_paid', 'commissions', 'net_gain_excluding_deposits']:
            self.assertEqual(filtered[field], all_sales[field])

    def test_window_contributions_respect_buys_and_exclude_unresolved_remaining_lots(self):
        statement = _parse_activity_pages(self.activity_fixture())
        report = {'period_start': '2024-02-29', 'date': '2024-04-01', 'window_sessions': 2,
                  'aggregation': 'cumulative', 'benchmark_start_close': 100,
                  'benchmark_daily': [{'date': '2024-03-01', 'close': 100}, {'date': '2024-04-01', 'close': 110}],
                  'stocks': [{'ticker': symbol, 'start_close': 80, 'close': close,
                              'daily': [{'date': '2024-03-01', 'expected_return_pct': 0},
                                        {'date': '2024-04-01', 'expected_return_pct': 5}]}
                             for symbol, close in [('NEW', 100), ('PART', 90), ('OLD', 100)]]}
        result = current_position_period_contributions(statement, report)
        self.assertEqual([row['ticker'] for row in result['excluded']], ['PART'])
        new = next(row for row in result['positions'] if row['ticker'] == 'NEW')
        self.assertEqual(new['pnl'], 100)  # Bought during window for 900; not the fictitious 800 anchor value.
        self.assertAlmostEqual(new['vs_index_pnl'], 10)
        self.assertAlmostEqual(new['vs_beta_pnl'], 55)
        self.assertEqual(result['pnl'], sum(row['pnl'] for row in result['positions']))
        self.assertEqual(result['vs_index_pnl'], sum(row['vs_index_pnl'] for row in result['positions']))
        report['aggregation'] = 'average_daily'
        averaged = current_position_period_contributions(statement, report)
        self.assertEqual(averaged['pnl'], result['pnl'] / 2)
        report['stocks'].pop()
        self.assertIn('error', current_position_period_contributions(statement, report))

    def test_window_after_statement_covers_all_fixed_positions(self):
        statement = _parse_activity_pages(self.activity_fixture())
        report = {'period_start': '2024-04-01', 'date': '2024-04-02', 'window_sessions': 1,
                  'aggregation': 'cumulative', 'benchmark_start_close': 100,
                  'benchmark_daily': [{'date': '2024-04-02', 'close': 102}],
                  'stocks': [{'ticker': symbol, 'start_close': start, 'close': end,
                              'daily': [{'date': '2024-04-02', 'expected_return_pct': 3}]}
                             for symbol, start, end in [('NEW', 100, 101), ('PART', 90, 100), ('OLD', 100, 102)]]}
        result = current_position_period_contributions(statement, report)
        self.assertEqual(result['excluded'], [])
        self.assertAlmostEqual(result['covered_weight_pct'], 100)
        self.assertEqual(result['pnl'], 120)
        self.assertAlmostEqual(result['vs_index_pnl'], 120 - 2400 * .02)
        self.assertAlmostEqual(result['vs_beta_pnl'], 120 - 2400 * .03)

    def activity_fixture(self):
        def performance(symbol, realized, unrealized):
            return '  '.join(map(str, [symbol, 0, realized, 0, 0, 0, realized, unrealized, 0, 0, 0, unrealized, realized + unrealized]))
        return ['\n'.join([
            'Activity Statement January 1, 2024 - April 1, 2024', 'Base Currency  USD',
            'Time Weighted Rate of Return  12.34%',
            'Starting Value  1000.00', 'Mark-to-Market  200.00', 'Deposits & Withdrawals  0.00',
            'Dividends  10.00', 'Withholding Tax  -1.00', 'Change in Dividend Accruals  0.00',
            'Interest  3.00', 'Change in Interest Accruals  0.00', 'Advisor Fees  -2.00',
            'Commissions  -1.00', 'Other FX Translations  0.00', 'Ending Value  1209.00',
            'Mark-to-Market Performance Summary',
            *['  '.join(map(str, [symbol, opening, ending, 0, 0, 0, 0, 0, 0, 0])) for symbol, opening, ending in
              [('NEW', 0, 10), ('PART', 0, 10), ('OLD', 5, 5), ('CLOSED', 1, 0)]],
            'Realized & Unrealized Performance Summary', 'Stocks',
            performance('NEW', 0, 100), performance('PART', 200, -100), performance('OLD', 0, 100), performance('CLOSED', 20, 0),
            performance('Total Stocks', 220, 100), performance('Total (All Assets)', 220, 100),
            'Open Positions', 'USD',
            'NEW  10  1  90  900  100  1000  100',
            'PART  10  1  100  1000  90  900  -100',
            'OLD  5  1  80  400  100  500  100',
            'Trades', 'Stocks', 'USD',
            'U999 NEW 2024-03-01, 10 89.9 90 -899 -1 900 0 1 O', '12:00:00',
            'U999 PART 2024-03-01, 20 100 100 -2000 0 2000 0 0 O', '12:00:00',
            'U999 PART 2024-03-04, -10 120 120 1200 0 -1000 200 0 C', '12:00:00',
            'U999 CLOSED 2024-03-04, -1 120 120 120 0 -100 20 0 C', '12:00:00',
            'Total  -1579  -1  1800  220  1',
            'Stock Yield Enhancement Program Securities Lent Fee Earned Details',
            'U999 2024-03-01 NEW 2024-03-01 1 100 2 1 0.50 L', 'Total  0.50',
            'Interest Accruals',
            'U999 2024-03-04 USD IBKR Managed Securities (SYEP) for February 2024  2.00',
        ])]

    def test_activity_report_reconciles_and_separates_lending_and_partial_sales(self):
        statement = _parse_activity_pages(self.activity_fixture())
        self.assertEqual(statement['reported_twr_pct'], '12.34')
        self.assertEqual(statement['reconciliation']['nav_bridge_difference'], '0.00')
        totals = activity_summary(statement)
        self.assertEqual(totals['realized_stocks'], 220)
        self.assertEqual(totals['unrealized_stocks'], 100)
        self.assertEqual(totals['lending_paid'], 2)
        self.assertEqual(totals['other_interest_paid'], 1)
        self.assertEqual(totals['lending_accrued'], .5)
        self.assertEqual(totals['realized_daily'][-1]['cumulative_realized'], 220)
        self.assertIn('Still held', next(row for row in totals['realized_by_symbol'] if row['symbol'] == 'PART')['position_status'])
        with self.assertRaisesRegex(ValueError, 'reconcile'):
            _parse_activity_pages([self.activity_fixture()[0].replace('Ending Value  1209.00', 'Ending Value  1309.00')])
        with self.assertRaisesRegex(ValueError, 'quantities do not reconcile'):
            _parse_activity_pages([self.activity_fixture()[0].replace('U999 NEW 2024-03-01, 10 ', 'U999 NEW 2024-03-01, 9 ')])

    def test_remaining_buy_dates_are_certified_only_without_disposal_or_carry_in(self):
        statement = _parse_activity_pages(self.activity_fixture())
        analysis = current_position_analysis(statement)
        self.assertEqual(analysis['verified_positions'], 1)
        positions = {row['symbol']: row for row in analysis['positions']}
        self.assertEqual(positions['NEW']['first_buy'], '2024-03-01')
        self.assertEqual(positions['PART']['lots'], [])
        self.assertIn('carry-in', positions['OLD']['date_status'])
        self.assertEqual(positions['PART']['unrealized_pnl'], -100)
        config = activity_portfolio_config(statement)
        self.assertEqual(config['positions'][0]['current_open_buys'][0]['basis'], '900')

    def test_current_price_valuation_requires_one_complete_date_and_original_basis(self):
        statement = _parse_activity_pages(self.activity_fixture())
        prices = {'prices': [{'date': '2024-04-02', 'prices': {'NEW': 101, 'PART': 110, 'OLD': 90}}]}
        analysis = current_position_analysis(statement, prices)
        self.assertEqual(analysis['as_of'], '2024-04-02')
        self.assertEqual(analysis['unrealized_pnl'], 260)
        self.assertTrue(analysis['is_estimate'])
        del prices['prices'][0]['prices']['PART']
        with self.assertRaisesRegex(ValueError, 'PART'):
            current_position_analysis(statement, prices)

    def test_open_buy_history_has_no_exposure_before_buy_and_excludes_sold_shares(self):
        statement = _parse_activity_pages(self.activity_fixture())
        prices = {'benchmark': '^GSPC', 'prices': [
            {'date': '2024-02-29', 'prices': {'NEW': 80, '^GSPC': 100}},
            {'date': '2024-03-01', 'prices': {'NEW': 91, '^GSPC': 100}},
            {'date': '2024-04-01', 'prices': {'NEW': 100, '^GSPC': 110}},
        ]}
        history = current_open_lot_history(statement, prices)
        self.assertEqual(history['daily'][0]['absolute_components'], {'NEW': 0})
        self.assertEqual(history['daily'][1]['absolute_components'], {'NEW': 10})
        self.assertAlmostEqual(history['daily'][-1]['components']['NEW'], 10)
        self.assertEqual(history['included'], ['NEW'])
        self.assertEqual(history['excluded'], ['PART', 'OLD'])
        prices['prices'].pop(1)
        with self.assertRaisesRegex(ValueError, 'purchase-date'):
            current_open_lot_history(statement, prices)

    def test_activity_reimport_and_overlapping_statement_rows_do_not_duplicate(self):
        statement = _parse_activity_pages(self.activity_fixture())
        with TemporaryDirectory() as folder, patch('stocks_agent.portfolio._parse_activity_pages', return_value=statement), patch('stocks_agent.portfolio.PdfReader') as reader:
            reader.return_value.is_encrypted = False
            db = Path(folder) / 'portfolio.sqlite3'
            import_activity_statement(b'%PDF-test', db)
            import_activity_statement(b'%PDF-test', db)
            statement['as_of'] = '2024-04-02'
            import_activity_statement(b'%PDF-test', db)
            self.assertEqual(latest_activity_statement(db)['as_of'], '2024-04-02')
            self.assertIn('IBKR holdings as of 2024-04-02', format_portfolio('holdings', db))
            self.assertEqual(len(format_portfolio('trades', db).splitlines()), 5)
            self.assertNotIn('U999', format_portfolio('trades', db))
            with sqlite3.connect(db) as connection:
                self.assertEqual(connection.execute('SELECT COUNT(*) FROM activity_trade_rows').fetchone()[0], 4)
                self.assertEqual(connection.execute('SELECT COUNT(*) FROM activity_statements').fetchone()[0], 2)
            statement['trades'][0]['commission'] = '-2'
            with self.assertRaisesRegex(ValueError, 'Changed overlapping'):
                import_activity_statement(b'%PDF-test', db)

    def test_estimates_extend_report_without_changing_actual_points(self):
        import pandas as pd
        dates = pd.bdate_range('2024-01-01', periods=65)
        as_of = str(dates[-1].date())
        snapshot = {'as_of': as_of, 'base_currency': 'USD', 'key_statistics': {'EndingNAV': '1100'},
            'holdings': [{'symbol': 'TEST', 'quantity': '10', 'currency': 'USD', 'side': 'LONG'}],
            'cash': [{'currency': 'USD', 'base_value': '100'}],
            'daily_returns': [{'date': str(day.date()), 'return_pct': (i % 3) - 1,
                              'benchmark_return_pct': ((i % 3) - 1) / 2} for i, day in enumerate(dates)]}
        prices = {'benchmark': '^GSPC', 'prices': [
            {'date': as_of, 'prices': {'TEST': 100, '^GSPC': 100}},
            {'date': str((dates[-1] + pd.Timedelta(days=1)).date()), 'prices': {'TEST': 105, '^GSPC': 102}},
        ]}
        extended = portfolio_history_with_estimates(snapshot, prices)
        actual = portfolio_return_summary(snapshot)
        self.assertEqual(len(extended['daily']), 66)
        self.assertEqual(extended['daily'][-2]['portfolio_cumulative_pct'], actual['daily'][-1]['portfolio_cumulative_pct'])
        self.assertFalse(extended['daily'][-2]['is_estimate'])
        self.assertTrue(extended['daily'][-1]['is_estimate'])
        self.assertEqual(extended['daily'][-1]['estimated_nav'], 1150)
    def test_return_gap_erosion_uses_rebased_period_returns(self):
        result = portfolio_gap_drawdown([
            {'date': '2024-01-01', 'portfolio_cumulative_pct': 0, 'benchmark_cumulative_pct': 0},
            {'date': '2024-06-30', 'portfolio_cumulative_pct': 50, 'benchmark_cumulative_pct': 10},
            {'date': '2024-11-18', 'portfolio_cumulative_pct': 20, 'benchmark_cumulative_pct': 10},
        ])
        self.assertEqual(result['peak_date'], '2024-06-30')
        self.assertEqual(result['peak_gap_pp'], 40)
        self.assertEqual(result['latest_gap_pp'], 10)
        self.assertEqual(result['change_pp'], -30)
        self.assertAlmostEqual(result['portfolio_return_since_peak_pct'], -20)
        self.assertAlmostEqual(result['benchmark_return_since_peak_pct'], 0)

    def test_gap_components_reconcile_with_cash_and_sign_changes(self):
        snapshot = {
            'as_of': '2024-04-01', 'base_currency': 'USD',
            'holdings': [{'symbol': 'TEST', 'quantity': '10', 'currency': 'USD', 'side': 'LONG'}],
            'cash': [{'base_value': '100', 'currency': 'USD'}],
        }
        prices = {'benchmark': '^GSPC', 'prices': [
            {'date': '2024-03-01', 'prices': {'TEST': 100, '^GSPC': 100}},
            {'date': '2024-03-04', 'prices': {'TEST': 105, '^GSPC': 102}},
            {'date': '2024-03-05', 'prices': {'TEST': 101, '^GSPC': 104}},
        ]}
        result = portfolio_gap_replay(snapshot, prices)
        self.assertEqual(result['starting_capital'], 1100)
        self.assertAlmostEqual(result['daily'][1]['net_gap'], 28)
        self.assertAlmostEqual(result['daily'][2]['net_gap'], -34)
        for row in result['daily']:
            self.assertAlmostEqual(sum(row['components'].values()), row['portfolio_pnl'] - row['benchmark_pnl'])
        del prices['prices'][-1]['prices']['TEST']
        self.assertIn('error', portfolio_gap_replay(snapshot, prices))

    def csv_fixture(self):
        rows = [
            ['Introduction', 'Header', 'BaseCurrency', 'AnalysisPeriod', 'PerformanceMeasure'],
            ['Introduction', 'Data', 'USD', 'January 1, 2024 to April 1, 2024 (Daily)', 'TWR'],
            ['Key Statistics', 'Header', 'EndingNAV', 'CumulativeReturn'],
            ['Key Statistics', 'Data', '1100', '2'],
            ['Open Position Summary', 'Header', 'Date', 'FinancialInstrument', 'Currency', 'Symbol', 'Description', 'Sector', 'Quantity', 'ClosePrice', 'Value', 'Cost Basis', 'UnrealizedP&L', 'FXRateToBase'],
            ['Open Position Summary', 'Data', '04/01/2024', 'Stocks', 'USD', 'TEST', 'Example', 'Broad', '10', '100', '1000', '900', '100', '1'],
            ['Open Position Summary', 'Data', 'Total', 'Stocks', 'USD', '', '', '', '', '', '1000', '900', '100'],
            ['Open Position Summary', 'Data', '04/01/2024', 'Cash', 'USD', 'USD', 'Dollar', 'Cash', '100', '1', '100', ' ', ' ', '1'],
            ['Performance by Symbol', 'Header', 'Symbol', 'Description', 'FinancialInstrument', 'Sector', 'Unrealized_P&L', 'Realized_P&L', 'Open'],
            ['Performance by Symbol', 'Data', 'TEST', 'Example', 'Stocks', 'Broad', '100', '20', 'Yes'],
            ['Performance by Symbol', 'Data', 'USD', 'Cash', 'Cash', 'Cash', '', '', 'Yes'],
            ['Trade Summary', 'Header', 'Financial Instrument', 'Currency', 'Symbol', 'Description', 'Sector', 'Quantity Bought', 'Average Price Bought', 'Proceeds Bought', 'Quantity Sold', 'Average Price Sold', 'Proceeds Sold'],
            ['Trade Summary', 'Data', 'Stocks', 'United States Dollar', 'TEST', 'Example', 'Broad', '10', '90', '-900', '0', '0', '0'],
        ]
        stream = StringIO()
        csv.writer(stream).writerows(rows)
        return stream.getvalue().encode()

    def test_csv_reconciles_and_persists_without_duplicate_imports(self):
        data = self.csv_fixture()
        snapshot = parse_ibkr_csv(data)
        self.assertEqual(snapshot['nav_reconciliation_difference'], '0')
        self.assertEqual(len(snapshot['holdings']), 1)
        self.assertEqual(len(snapshot['performance']), 1)
        config = portfolio_config(snapshot)
        self.assertEqual(config['positions'][0]['average_cost'], '90')
        self.assertNotIn('trade_date', config['positions'][0])
        self.assertEqual(config['trade_summary'][0]['buy_quantity'], '10')
        with TemporaryDirectory() as folder:
            db = Path(folder) / 'portfolio.sqlite3'
            self.assertIn('Saved', import_ibkr_csv(data, db))
            self.assertIn('already saved', import_ibkr_csv(data, db))
            loaded = latest_snapshot(db)
            self.assertTrue(loaded.pop('imported_at'))
            self.assertEqual(loaded, snapshot)
        with self.assertRaisesRegex(ValueError, 'reconcile'):
            parse_ibkr_csv(data.replace(b'1100', b'1200'))

    def test_fixed_holdings_pnl_requires_complete_dated_coverage(self):
        snapshot = parse_ibkr_csv(self.csv_fixture())
        comparison = {'date': '2024-04-02', 'benchmark_return_pct': -2, 'stocks': [{
            'ticker': 'TEST', 'date': '2024-04-02', 'previous_close': 100, 'close': 97,
            'expected_return_pct': -4, 'beta': 2,
        }]}
        result = estimate_snapshot_day_pnl(snapshot, comparison)
        self.assertEqual(result['pnl'], -30)
        self.assertEqual(result['benchmark_pnl'], -22)
        self.assertEqual(result['vs_index_pnl'], -8)
        self.assertEqual(result['expected_pnl'], -40)
        self.assertIn('error', estimate_snapshot_day_pnl(snapshot, dict(comparison, stocks=[])))
        self.assertIn('error', estimate_snapshot_day_pnl(snapshot, dict(comparison, date='2024-04-01')))

    def test_actual_portfolio_beta_uses_reported_paired_returns(self):
        from datetime import date, timedelta
        rows = [{
            'date': (date(2024, 1, 1) + timedelta(days=i)).isoformat(),
            'benchmark_return_pct': (i % 5) - 2, 'return_pct': 2 * ((i % 5) - 2),
        } for i in range(65)]
        result = portfolio_return_summary({'daily_returns': rows})
        self.assertAlmostEqual(result['beta'], 2)
        self.assertAlmostEqual(result['correlation'], 1)
        self.assertEqual(result['latest_session']['sample_size'], 64)
        self.assertEqual(result['latest_session']['baseline_end'], rows[-2]['date'])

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
