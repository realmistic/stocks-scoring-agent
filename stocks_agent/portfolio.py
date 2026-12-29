"""Import and query dated Interactive Brokers PortfolioAnalyst snapshots."""

import argparse
import csv
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import re
import sqlite3

from pypdf import PdfReader
from pypdf.errors import PyPdfError

MAX_PDF_BYTES = 20 * 1024 * 1024
_PERIOD = re.compile(r"Analysis Period:\s*([A-Za-z]+ \d{1,2}, \d{4})\s*[-–]\s*([A-Za-z]+ \d{1,2}, \d{4})")
_HOLDING_DATE = re.compile(r"(LONG|SHORT) POSITIONS AS OF (\d{1,2}/\d{1,2}/\d{4})")
_ASSET = re.compile(r"(.+?) \(([A-Z]{3})\)")
_HEADERS = {
    "Open Position Summary": ("Quantity", "Close Price", "Value", "Cost Basis", "Unrealized P&L", "Base Value"),
    "Performance by Symbol": ("Avg Weight", "Return", "Contribution", "Unrealized P&L", "Realized P&L", "Open"),
    "Trade Summary": ("Quantity", "Average Price", "Proceeds", "Quantity", "Average Price", "Proceeds"),
}


def _decimal(value: str) -> str:
    value = value.replace(",", "").strip()
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError("Non-finite value in statement.")
    return format(number, "f")


def _read_snapshot(pages) -> dict:
    snapshot: dict = {"holdings": [], "performance": [], "trade_summary": []}
    period = None
    holding_date = None
    base_currency = None
    asset = currency = side = None
    sections_seen = set()
    for page in pages:
        if period is None:
            period = _PERIOD.search(page)
        lines = [re.split(r"\s{2,}", line.strip()) for line in page.splitlines() if line.strip()]
        if not lines:
            continue
        section = lines[0][0].removesuffix(" (Cont.)")
        if section == "Account Overview":
            for index, row in enumerate(lines[:-1]):
                if row[0] == "BASE CURRENCY":
                    base_currency = row[1] if len(row) > 1 else lines[index + 1][0]
            continue
        if section not in _HEADERS:
            continue
        if section == lines[0][0]:
            asset = currency = side = None
        in_table = False
        for row in lines[1:]:
            label = row[0]
            position_date = _HOLDING_DATE.fullmatch(label) if section == "Open Position Summary" else None
            if position_date:
                side, date = position_date.groups()
                if holding_date and date != holding_date:
                    raise ValueError("Position tables contain different valuation dates.")
                holding_date = date
                asset = currency = None
            elif row[:2] == ["Symbol", "Description"]:
                in_table = tuple(row[3:]) == _HEADERS[section]
                if in_table:
                    sections_seen.add(section)
                elif len(row) > 3:
                    raise ValueError(f"Unsupported {section} columns.")
            elif in_table and len(row) == 1:
                asset_and_currency = _ASSET.fullmatch(label)
                if asset_and_currency:
                    asset, currency = asset_and_currency.groups()
                elif label != "Total":
                    asset, currency = label, None
            elif (
                in_table and len(row) > 2 and not label.startswith("Total")
                and label != "PortfolioAnalyst" and asset != "Cash"
            ):
                if len(row) != 9 or not asset:
                    raise ValueError(f"Unexpected row in {section}.")
                symbol, description, sector, *values = row
                item = {"symbol": symbol, "description": description, "sector": sector, "asset": asset}
                if section == "Open Position Summary":
                    if not currency or not side:
                        raise ValueError("Missing position currency or side.")
                    fields = ("quantity", "close_price", "value", "cost_basis", "unrealized_pnl", "base_value")
                    item.update(zip(fields, map(_decimal, values)))
                    snapshot["holdings"].append(dict(item, currency=currency, side=side))
                elif section == "Performance by Symbol":
                    if values[5] not in ("Yes", "No"):
                        raise ValueError("Invalid Open field in Performance by Symbol.")
                    snapshot["performance"].append(dict(
                        item, unrealized_pnl=_decimal(values[3]), realized_pnl=_decimal(values[4]),
                        open=values[5] == "Yes",
                    ))
                else:
                    if not currency:
                        raise ValueError("Missing trade summary currency.")
                    fields = ("buy_quantity", "buy_average_price", "buy_proceeds",
                              "sell_quantity", "sell_average_price", "sell_proceeds")
                    item.update(zip(fields, map(_decimal, values)))
                    snapshot["trade_summary"].append(dict(item, currency=currency))

    if (
        not period or not holding_date or not base_currency or not re.fullmatch("[A-Z]{3}", base_currency)
        or "Open Position Summary" not in sections_seen or "Performance by Symbol" not in sections_seen
        or not snapshot["performance"]
    ):
        raise ValueError("Select an IBKR PortfolioAnalyst PDF with Open Position Summary and Performance by Symbol.")
    period_start, period_end = (
        datetime.strptime(date, "%B %d, %Y").date().isoformat() for date in period.groups()
    )
    as_of = datetime.strptime(holding_date, "%m/%d/%Y").date().isoformat()
    if period_start > period_end or as_of != period_end:
        raise ValueError("The position date must match the end of the report period.")
    return dict(snapshot, as_of=as_of, period_start=period_start, base_currency=base_currency)


def parse_ibkr_pdf(data: bytes) -> dict:
    """Read the sections used for positions, realized P&L, and trade totals."""
    if len(data) > MAX_PDF_BYTES or not data.startswith(b"%PDF-"):
        raise ValueError("Upload a PDF of 20 MB or less.")
    try:
        pdf = PdfReader(BytesIO(data))
        if pdf.is_encrypted:
            raise ValueError("Export an unencrypted PortfolioAnalyst PDF.")
        return _read_snapshot(page.extract_text(extraction_mode="layout") or "" for page in pdf.pages)
    except (InvalidOperation, PyPdfError, RecursionError):
        raise ValueError("Could not read the PortfolioAnalyst tables. Check the PDF and export format.") from None


def _database_path(path: str | Path | None) -> Path:
    return Path(path or os.getenv("PORTFOLIO_DB_PATH") or ".portfolio/portfolio.sqlite3").expanduser()


def _parse_activity_pages(pages: list[str]) -> dict:
    """Parse the supported USD stock Activity Statement tables, preserving broker P&L."""
    if not pages:
        raise ValueError('The Activity Statement has no readable pages.')
    first = pages[0]
    period = re.search(r'Activity Statement\s+([A-Za-z]+ \d{1,2}, \d{4}) - ([A-Za-z]+ \d{1,2}, \d{4})', first)
    if not period or not re.search(r'Base Currency\s+USD\b', first):
        raise ValueError('Expected a dated USD Activity Statement.')
    start, end = [datetime.strptime(value, '%B %d, %Y').date().isoformat() for value in period.groups()]
    sections = {'Mark-to-Market Performance Summary', 'Realized & Unrealized Performance Summary',
                'Open Positions', 'Net Stock Position Summary', 'Trades', 'Corporate Actions | Glossary',
                'Stock Yield Enhancement Program Securities Lent Fee Earned Details'}
    state, asset, currency, pending = '', 'Stocks', 'USD', None
    trades, holdings, performance, lending, payments, actions, quantities = [], [], [], [], [], [], {}
    controls, cashflow = {}, {}
    labels = ['Starting Value', 'Mark-to-Market', 'Deposits & Withdrawals', 'Dividends', 'Withholding Tax',
              'Change in Dividend Accruals', 'Interest', 'Change in Interest Accruals', 'Advisor Fees',
              'Commissions', 'Other FX Translations', 'Ending Value']
    for label in labels:
        match = re.search(r'(?:^|\s{2,})' + re.escape(label) + r'\s+(-?[\d,]+\.\d+)\s*$', first, re.M)
        if match:
            cashflow[label] = _decimal(match[1])
    for page_number, text in enumerate(pages, 1):
        for line in text.splitlines():
            raw = line.strip()
            paid = re.search(r'\b(U\d+)\s+(\d{4}-\d{2}-\d{2})\s+(USD IBKR Managed Securities \(SYEP\) for .+?)\s+(-?[\d,]+\.\d{2})\s*$', line)
            if paid:
                payments.append({'account': paid[1], 'date': paid[2], 'description': paid[3], 'amount': _decimal(paid[4])})
            if raw in sections:
                state = raw
                continue
            if raw in {'Cash Report', 'Withholding Tax', 'Interest Accruals'}:
                state = ''
            if raw in {'Stocks', 'Forex'}:
                asset = raw
                continue
            if raw in {'USD', 'GBP', 'EUR'}:
                currency = raw
                continue
            parts = re.split(r'\s{2,}', raw)
            if state == 'Mark-to-Market Performance Summary' and len(parts) >= 10 and not parts[0].startswith(('Total', 'Symbol')):
                try:
                    quantities[parts[0]] = {'opening_quantity': _decimal(parts[1]), 'ending_quantity': _decimal(parts[2])}
                except (InvalidOperation, ValueError):
                    pass
            elif state == 'Realized & Unrealized Performance Summary' and len(parts) == 13:
                try:
                    numbers = [_decimal(x) for x in parts[1:]]
                except (InvalidOperation, ValueError):
                    continue
                item = {'symbol': parts[0], 'asset': asset, 'realized_pnl': numbers[5], 'unrealized_pnl': numbers[10]}
                if parts[0].startswith('Total'):
                    controls[parts[0]] = item
                else:
                    performance.append(item)
            elif state == 'Open Positions' and len(parts) >= 8 and not parts[0].startswith(('Total', 'Symbol')):
                try:
                    numbers = [_decimal(x) for x in parts[1:8]]
                except (InvalidOperation, ValueError):
                    continue
                if currency != 'USD' or numbers[1] != '1':
                    raise ValueError('This Activity import supports USD stock/ETF positions with multiplier 1.')
                holdings.append(dict(zip(
                    ['quantity', 'multiplier', 'average_cost', 'cost_basis', 'close_price', 'value', 'unrealized_pnl'], numbers),
                    symbol=parts[0], currency=currency, side='SHORT' if Decimal(numbers[0]) < 0 else 'LONG'))
            elif state == 'Trades':
                tokens = raw.split()
                if re.match(r'^U\d+\s+\S+\s+\d{4}-\d{2}-\d{2},', raw):
                    if pending is not None:
                        raise ValueError('A trade row is missing its statement time.')
                    if asset == 'Stocks':
                        if currency != 'USD' or len(tokens) != 12:
                            raise ValueError(f'Unsupported stock trade columns on page {page_number}.')
                        pending = dict(zip(
                            ['quantity', 'trade_price', 'close_price', 'proceeds', 'commission', 'basis', 'realized_pnl', 'mtm_pnl'],
                            [_decimal(x) for x in tokens[3:11]]), account=tokens[0], symbol=tokens[1],
                            date=tokens[2].rstrip(','), code=tokens[-1], currency=currency, page=page_number)
                elif pending is not None and re.fullmatch(r'\d{2}:\d{2}:\d{2}', raw):
                    pending['timestamp'] = pending['date'] + 'T' + raw
                    trades.append(pending)
                    pending = None
                elif asset == 'Stocks' and len(tokens) == 6 and tokens[0] == 'Total':
                    controls['trade_realized'] = _decimal(tokens[4])
                    controls['trade_commissions'] = _decimal(tokens[2])
            elif state == 'Corporate Actions | Glossary':
                if 'Split 2 for 1' in raw:
                    match = re.match(r'(U\d+)\s+\d{4}-\d{2}-\d{2}\s+(\d{4}-\d{2}-\d{2}),.*?\b([A-Z]+)\([^)]*\).*?\s{2,}(-?[\d,.]+)\s+', raw)
                    if match:
                        actions.append({'account': match[1], 'date': match[2], 'symbol': match[3],
                                        'quantity_change': _decimal(match[4]), 'type': 'Split 2 for 1'})
            elif state == 'Stock Yield Enhancement Program Securities Lent Fee Earned Details':
                tokens = raw.split()
                if len(tokens) == 10 and re.fullmatch(r'U\d+', tokens[0]):
                    lending.append({'account': tokens[0], 'date': tokens[1], 'symbol': tokens[2],
                                    'amount': _decimal(tokens[8])})
                elif len(tokens) == 2 and tokens[0] == 'Total':
                    controls['lending_accrued'] = _decimal(tokens[1])
    if pending is not None or not trades or not holdings or 'Total Stocks' not in controls or 'Total (All Assets)' not in controls:
        raise ValueError('Activity Statement is missing required trades, positions or P&L totals.')
    for row in trades:
        if not start <= row['date'] <= end:
            raise ValueError('A stock trade date falls outside the statement period.')
    realized = sum((Decimal(row['realized_pnl']) for row in trades), Decimal(0))
    target = Decimal(controls['Total Stocks']['realized_pnl'])
    if abs(realized - target) > max(Decimal('.05'), Decimal('.005') * len(trades)):
        raise ValueError('Dated stock trade P&L does not reconcile with the stock P&L summary.')
    holding_pnl = sum((Decimal(row['unrealized_pnl']) for row in holdings), Decimal(0))
    if abs(holding_pnl - Decimal(controls['Total Stocks']['unrealized_pnl'])) > Decimal('.10'):
        raise ValueError('Open-position unrealised P&L does not reconcile with the summary.')
    if len({row['symbol'] for row in holdings}) != len(holdings):
        raise ValueError('Expected consolidated positions with one row per symbol.')
    stock_symbols = {row['symbol'] for row in performance if row['asset'] == 'Stocks'} | {row['symbol'] for row in trades}
    for symbol in stock_symbols:
        position = quantities.get(symbol)
        if position is None:
            raise ValueError('Missing beginning/ending stock quantity for ' + symbol)
        rolled = Decimal(position['opening_quantity']) + sum(Decimal(row['quantity']) for row in trades if row['symbol'] == symbol)
        rolled += sum(Decimal(row['quantity_change']) for row in actions if row['symbol'] == symbol)
        if abs(rolled - Decimal(position['ending_quantity'])) > Decimal('.0001'):
            raise ValueError(f'{symbol}: quantities do not reconcile; transfers or unsupported corporate actions need an Activity Flex export.')
    for holding in holdings:
        position = quantities.get(holding['symbol'])
        if not position or Decimal(position['ending_quantity']) != Decimal(holding['quantity']):
            raise ValueError('Ending quantity does not match Open Positions for ' + holding['symbol'])
    if set(cashflow) != set(labels):
        raise ValueError('The Activity Statement is missing NAV reconciliation fields.')
    bridge_difference = Decimal(cashflow['Ending Value']) - Decimal(cashflow['Starting Value']) - sum(
        (Decimal(value) for key, value in cashflow.items() if key not in {'Starting Value', 'Ending Value'}), Decimal(0))
    if abs(bridge_difference) > Decimal('.10'):
        raise ValueError('The statement NAV bridge does not reconcile.')
    # PDF rows can aggregate fills (code P); these IDs identify statement rows,
    # not broker execution IDs. Identical rows retain their occurrence number.
    occurrences = {}
    for row in trades:
        identity = {k: v for k, v in row.items() if k != 'page'}
        digest = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        occurrences[digest] = occurrences.get(digest, 0) + 1
        row['row_id'] = f'{digest}:{occurrences[digest]}'
    twr = re.search(r'Time Weighted Rate of Return\s+(-?[\d.]+)%', first)
    return {'period_start': start, 'as_of': end, 'base_currency': 'USD', 'holdings': holdings,
            'reported_twr_pct': _decimal(twr[1]) if twr else None,
            'trades': trades, 'performance': performance, 'controls': controls, 'cashflow': cashflow,
            'lending_accruals': lending, 'lending_payments': payments, 'opening_positions': quantities,
            'corporate_actions': actions, 'source_kind': 'IBKR Activity Statement PDF',
            'reconciliation': {'stock_realized_detail_difference': str(realized - target),
                               'stock_quantity_mismatches': '0',
                               'nav_bridge_difference': str(bridge_difference),
                               'stock_unrealized_detail_difference': str(holding_pnl - Decimal(controls['Total Stocks']['unrealized_pnl']))}}


def import_activity_statement(data: bytes, database: str | Path | None = None) -> dict:
    """Import validated Activity facts and deduplicate overlapping statement trade rows."""
    if len(data) > MAX_PDF_BYTES or not data.startswith(b'%PDF-'):
        raise ValueError('Select an Activity Statement PDF of 20 MB or less.')
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise ValueError('Select an unencrypted Activity Statement.')
        result = _parse_activity_pages([page.extract_text(extraction_mode='layout') or '' for page in reader.pages])
    except (InvalidOperation, PyPdfError, RecursionError):
        raise ValueError('Could not read the supported Activity Statement tables.') from None
    digest = sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    path = _database_path(database)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS activity_statements (digest TEXT PRIMARY KEY, as_of TEXT, payload TEXT, imported_at TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS activity_trade_rows (row_id TEXT PRIMARY KEY, payload TEXT)')
        def trade_key(row):
            return tuple(row[field] for field in ('account', 'symbol', 'timestamp', 'quantity', 'trade_price', 'code'))
        def trade_facts(row):
            return {key: value for key, value in row.items() if key not in {'page', 'row_id'}}
        existing = {}
        for (payload,) in db.execute('SELECT payload FROM activity_trade_rows'):
            row = json.loads(payload)
            existing[trade_key(row)] = trade_facts(row)
        for row in result['trades']:
            if trade_key(row) in existing and existing[trade_key(row)] != trade_facts(row):
                raise ValueError('Changed overlapping trade rows require execution-ID Flex reconciliation; the import was not saved.')
        db.execute('INSERT INTO activity_statements VALUES (?, ?, ?, ?) ON CONFLICT(digest) DO UPDATE SET imported_at=excluded.imported_at',
                   (digest, result['as_of'], json.dumps(result), now))
        for row in result['trades']:
            db.execute('INSERT OR IGNORE INTO activity_trade_rows VALUES (?, ?)', (row['row_id'], json.dumps(row)))
    return dict(result, imported_at=now)


def latest_activity_statement(database: str | Path | None = None) -> dict | None:
    path = _database_path(database)
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='activity_statements'").fetchone():
            return None
        row = db.execute('SELECT payload, imported_at FROM activity_statements ORDER BY as_of DESC, imported_at DESC LIMIT 1').fetchone()
    return dict(json.loads(row[0]), imported_at=row[1]) if row else None


def activity_trade_log(statement: dict, symbol: str = '', side: str = 'All') -> list[dict]:
    """Return broker stock/ETF rows newest first, scoped to one reconciled statement."""
    if side not in ('All', 'Buy', 'Sell'):
        raise ValueError('Choose All, Buy or Sell.')
    symbol = symbol.strip().upper()
    rows = []
    for trade in statement['trades']:
        if symbol and trade['symbol'] != symbol:
            continue
        quantity = Decimal(trade['quantity'])
        direction = 'Buy' if quantity > 0 else 'Sell'
        if side != 'All' and direction != side:
            continue
        rows.append({
            'Time': trade['timestamp'].replace('T', ' '), 'Ticker': trade['symbol'],
            'Side': direction, 'Shares': str(abs(quantity)), 'Price': trade['trade_price'],
            'Proceeds': trade['proceeds'], 'Commission': trade['commission'],
            'Realised P&L': trade['realized_pnl'], 'IBKR code': trade['code'],
        })
    return sorted(rows, key=lambda row: row['Time'], reverse=True)


def activity_summary(statement: dict, excluded_realized_symbols: list[str] | None = None) -> dict:
    """Broker-reported period flows and cost-basis P&L, without double counting income/fees."""
    cashflow = statement['cashflow']
    paid = sum((Decimal(row['amount']) for row in statement['lending_payments']), Decimal(0))
    current = {row['symbol'] for row in statement['holdings']}
    excluded = set(excluded_realized_symbols or [])
    excluded_pnl = sum((Decimal(row['realized_pnl']) for row in statement['trades'] if row['symbol'] in excluded), Decimal(0))
    realized = {}
    daily = {}
    for row in statement['trades']:
        if row['symbol'] in excluded:
            continue
        value = Decimal(row['realized_pnl'])
        if value:
            realized[row['symbol']] = realized.get(row['symbol'], Decimal(0)) + value
            daily[row['date']] = daily.get(row['date'], Decimal(0)) + value
    cumulative, history = Decimal(0), []
    for day, value in sorted(daily.items()):
        cumulative += value
        history.append({'date': day, 'realized_pnl': float(value), 'cumulative_realized': float(cumulative)})
    return {
        'realized_stocks': float(Decimal(statement['controls']['Total Stocks']['realized_pnl']) - excluded_pnl),
        'realized_all_assets': float(Decimal(statement['controls']['Total (All Assets)']['realized_pnl']) - excluded_pnl),
        'excluded_realized_symbols': sorted(excluded), 'excluded_realized_pnl': float(excluded_pnl),
        'unrealized_stocks': float(statement['controls']['Total Stocks']['unrealized_pnl']),
        'commissions': float(cashflow['Commissions']), 'advisor_fees': float(cashflow['Advisor Fees']),
        'lending_paid': float(paid), 'lending_accrued': float(statement['controls'].get('lending_accrued', 0)),
        'other_interest_paid': float(Decimal(cashflow['Interest']) - paid),
        'dividends': float(cashflow['Dividends']), 'withholding_tax': float(cashflow['Withholding Tax']),
        'net_gain_excluding_deposits': float(Decimal(cashflow['Ending Value']) - Decimal(cashflow['Starting Value']) - Decimal(cashflow['Deposits & Withdrawals'])),
        'realized_by_symbol': [{'symbol': symbol, 'realized_pnl': float(value),
                               'position_status': 'Still held (includes partial sales)' if symbol in current else 'Fully closed'}
                              for symbol, value in sorted(realized.items(), key=lambda item: item[1])],
        'realized_daily': history,
    }


def _current_acquisitions(statement: dict, holding: dict) -> dict:
    """Certify only untouched, fully reconciled opening buys; never infer a tax-lot disposal method."""
    symbol = holding['symbol']
    trades = [row for row in statement['trades'] if row['symbol'] == symbol]
    initial = statement['opening_positions'].get(symbol)
    status = 'Remaining lots unresolved'
    if initial and Decimal(initial['opening_quantity']) != 0:
        status = 'Includes carry-in / remaining lots unresolved'
    # A sale might have selected specific lots. Even a closed-and-reopened symbol
    # is conservatively unresolved until account-level remaining lots are supplied.
    if (initial and Decimal(initial['opening_quantity']) == 0
        and Decimal(initial['ending_quantity']) == Decimal(holding['quantity'])
        and trades and all(Decimal(row['quantity']) > 0 and 'O' in row['code'].split(';') for row in trades)
        and not any(row['symbol'] == symbol for row in statement['corporate_actions'])
        and sum(Decimal(row['quantity']) for row in trades) == Decimal(holding['quantity'])
        and abs(sum(Decimal(row['basis']) for row in trades) - Decimal(holding['cost_basis'])) <= max(Decimal('.01'), Decimal('.005') * len(trades))):
        return {'date_status': 'Verified current buys', 'first_buy': min(row['date'] for row in trades),
                'last_buy': max(row['date'] for row in trades),
                'lots': [{'date': row['date'], 'quantity': row['quantity'], 'basis': row['basis'],
                          'trade_price': row['trade_price'], 'commission': row['commission']} for row in trades]}
    return {'date_status': status, 'first_buy': None, 'last_buy': None, 'lots': []}


def current_position_analysis(statement: dict, prices: dict | None = None, metadata: dict | None = None) -> dict:
    """Value remaining broker positions at one dated close; retain their actual cost basis.

    Source valuations use reported P&L. Forward valuations require complete USD
    prices after the statement. No historical quantity or disposal assumption.
    """
    from math import isfinite
    known = {row['symbol']: row for row in (metadata or {}).get('holdings', [])}
    quote = None
    if prices is not None:
        if prices.get('error'):
            raise ValueError(prices['error'])
        records = prices.get('prices', [])
        if not records or records[-1]['date'] <= statement['as_of']:
            raise ValueError('Forward valuation requires a price date after the statement.')
        quote = records[-1]
    positions = []
    for holding in statement['holdings']:
        if holding['currency'] != 'USD':
            raise ValueError('Current position valuation supports USD positions only.')
        symbol = holding['symbol']
        price = float(holding['close_price']) if quote is None else quote['prices'].get(symbol)
        if price is None or not isfinite(price) or price <= 0:
            raise ValueError('Missing valid same-date price for ' + symbol)
        quantity, basis = float(holding['quantity']), float(holding['cost_basis'])
        value = float(holding['value']) if quote is None else quantity * price
        pnl = float(holding['unrealized_pnl']) if quote is None else value - basis
        dates = _current_acquisitions(statement, holding)
        positions.append({
            'symbol': symbol, 'quantity': quantity, 'cost_basis': basis, 'price': price,
            'value': value, 'unrealized_pnl': pnl, 'return_on_cost_pct': 100 * pnl / abs(basis) if basis else None,
            'sector': known.get(symbol, {}).get('sector', 'Unclassified'),
            'asset': known.get(symbol, {}).get('asset', 'Stocks / ETFs'), **dates,
        })
    gross = sum(abs(row['value']) for row in positions)
    for row in positions:
        row['weight_pct'] = abs(row['value']) / gross * 100 if gross else 0
        row['gain_loss'] = 'Gains' if row['unrealized_pnl'] > .005 else 'Losses' if row['unrealized_pnl'] < -.005 else 'Flat'
    return {'as_of': quote['date'] if quote else statement['as_of'], 'is_estimate': quote is not None,
            'fetched_at': prices.get('fetched_at') if prices else None, 'positions': positions,
            'unrealized_pnl': sum(row['unrealized_pnl'] for row in positions) if quote else float(statement['controls']['Total Stocks']['unrealized_pnl']),
            'value': sum(row['value'] for row in positions), 'cost_basis': sum(row['cost_basis'] for row in positions),
            'verified_positions': sum(bool(row['lots']) for row in positions)}


def current_open_lot_history(statement: dict, prices: dict) -> dict:
    """History of certified remaining buys only, zero exposure before each acquisition.

    The index alternative invests each lot's commission-inclusive basis at the
    purchase-date index close. Intraday benchmark execution is unavailable.
    Excludes dividends, lending and later fees. Unresolved positions are omitted.
    """
    from math import isfinite
    analysis = current_position_analysis(statement)
    positions = [row for row in analysis['positions'] if row['lots']]
    if not positions or prices.get('error'):
        raise ValueError(prices.get('error', 'No current buys have fully verified dates.'))
    benchmark, records = prices['benchmark'], prices['prices']
    if not records or records[-1]['date'] < statement['as_of']:
        raise ValueError('Open-lot history must reach the statement date.')
    by_date = {row['date']: row['prices'] for row in records}
    for position in positions:
        for lot in position['lots']:
            if lot['date'] not in by_date:
                raise ValueError('Missing purchase-date index close: ' + lot['date'])
    daily = []
    for row in records:
        absolute, relative = {}, {}
        for position in positions:
            symbol = position['symbol']
            pnl, index_pnl = 0., 0.
            for lot in position['lots']:
                if lot['date'] > row['date']:
                    continue
                price, index, entry_index = row['prices'].get(symbol), row['prices'].get(benchmark), by_date[lot['date']].get(benchmark)
                if any(value is None or not isfinite(value) or value <= 0 for value in (price, index, entry_index)):
                    raise ValueError('Incomplete dated price coverage for ' + symbol)
                basis = float(lot['basis'])
                pnl += float(lot['quantity']) * price - basis
                index_pnl += basis * (index / entry_index - 1)
            absolute[symbol], relative[symbol] = pnl, pnl - index_pnl
        daily.append({'date': row['date'], 'absolute_components': absolute, 'components': relative})
    return {'daily': daily, 'starting_capital': sum(float(lot['basis']) for position in positions for lot in position['lots']),
            'included': [row['symbol'] for row in positions],
            'excluded': [row['symbol'] for row in analysis['positions'] if not row['lots']],
            'fetched_at': prices.get('fetched_at')}


def activity_holdings_snapshot(statement: dict, metadata: dict | None = None) -> dict:
    """Adapt current Activity holdings for shared forward-price calculations."""
    known = {row['symbol']: row for row in (metadata or {}).get('holdings', [])}
    holdings = [dict(row, asset=known.get(row['symbol'], {}).get('asset', 'Stocks'),
                     sector=known.get(row['symbol'], {}).get('sector', 'Unclassified'), base_value=row['value'])
                for row in statement['holdings']]
    residual = Decimal(statement['cashflow']['Ending Value']) - sum(Decimal(row['value']) for row in holdings)
    return dict(statement, holdings=holdings,
                cash=[{'currency': 'USD', 'base_value': str(residual), 'description': 'Cash plus reported accruals'}],
                trade_summary=[])


def activity_portfolio_config(statement: dict, metadata: dict | None = None) -> dict:
    """Private alert configuration with source basis and only certified remaining-buy dates."""
    config = portfolio_config(activity_holdings_snapshot(statement, metadata))
    analysis = current_position_analysis(statement, metadata=metadata)
    dates = {row['symbol']: row for row in analysis['positions']}
    for position in config['positions']:
        row = dates[position['ticker']]
        position.update(acquisition_date_status=row['date_status'], current_open_buys=row['lots'])
    config.pop('trade_summary_note', None)
    return config


def parse_ibkr_csv(data: bytes) -> dict:
    """Read a sectioned PortfolioAnalyst CSV, not an execution-level Activity ledger."""
    if len(data) > MAX_PDF_BYTES:
        raise ValueError('CSV must be 20 MB or less.')
    sections: dict[str, list[dict]] = {}
    headers = {}
    wanted = {
        'Introduction', 'Key Statistics', 'Open Position Summary', 'Performance by Symbol',
        'Trade Summary', 'Time Period Benchmark Comparison', 'Cumulative Benchmark Comparison',
        'Risk Measures Benchmark Comparison', 'Corporate Actions',
    }
    for number, row in enumerate(csv.reader(StringIO(data.decode('utf-8-sig'))), 1):
        if len(row) < 2 or row[0] not in wanted:
            continue
        section, kind, *values = row
        if kind == 'Header':
            headers[section] = values
        elif kind == 'Data':
            if section == 'Open Position Summary' and values and values[0] == 'Total':
                continue  # IBKR omits the trailing FX field on subtotal lines.
            if section not in headers or len(headers[section]) != len(values):
                raise ValueError(f'Unexpected {section} columns at CSV line {number}.')
            sections.setdefault(section, []).append(dict(zip(headers[section], values)))
    try:
        intro = sections['Introduction'][0]
        period = re.fullmatch(r'(.+?) to (.+?) \(Daily\)', intro['AnalysisPeriod'])
        if not period or intro['PerformanceMeasure'] != 'TWR':
            raise ValueError('Expected a daily TWR report.')
        start, end = [datetime.strptime(part, '%B %d, %Y').date().isoformat() for part in period.groups()]
        currency = intro['BaseCurrency']
        if not re.fullmatch('[A-Z]{3}', currency) or start > end:
            raise ValueError('Invalid report dates or base currency.')
        holdings, cash, performance, trades = [], [], [], []
        for row in sections['Open Position Summary']:
            if row['Date'] == 'Total':
                continue
            if datetime.strptime(row['Date'], '%m/%d/%Y').date().isoformat() != end:
                raise ValueError('Position dates do not match the report end.')
            value = Decimal(_decimal(row['Value']))
            fx = Decimal(_decimal(row['FXRateToBase']))
            item = {
                'symbol': row['Symbol'], 'description': row['Description'], 'sector': row['Sector'],
                'asset': row['FinancialInstrument'], 'currency': row['Currency'],
                'quantity': _decimal(row['Quantity']), 'close_price': _decimal(row['ClosePrice']),
                'value': str(value), 'base_value': str(value * fx), 'fx_rate_to_base': str(fx),
                'side': 'SHORT' if Decimal(row['Quantity']) < 0 else 'LONG',
            }
            if item['asset'] == 'Cash':
                cash.append(item)
            else:
                item.update(cost_basis=_decimal(row['Cost Basis']), unrealized_pnl=_decimal(row['UnrealizedP&L']))
                holdings.append(item)
        for row in sections['Performance by Symbol']:
            if not row['FinancialInstrument'] or row['FinancialInstrument'] == 'Cash' or row['Symbol'].startswith('Total'):
                continue
            performance.append({
                'symbol': row['Symbol'], 'description': row['Description'], 'sector': row['Sector'],
                'asset': row['FinancialInstrument'], 'open': row['Open'] == 'Yes',
                'unrealized_pnl': _decimal(row['Unrealized_P&L']),
                'realized_pnl': _decimal(row['Realized_P&L']),
            })
        for row in sections.get('Trade Summary', []):
            if not row['Symbol'] or row['Symbol'].startswith('Total'):
                continue
            trades.append({
                'symbol': row['Symbol'], 'description': row['Description'], 'sector': row['Sector'],
                'asset': row['Financial Instrument'], 'currency_label': row['Currency'],
                **{target: _decimal(row[source]) for target, source in [
                    ('buy_quantity', 'Quantity Bought'), ('buy_average_price', 'Average Price Bought'),
                    ('buy_proceeds', 'Proceeds Bought'), ('sell_quantity', 'Quantity Sold'),
                    ('sell_average_price', 'Average Price Sold'), ('sell_proceeds', 'Proceeds Sold'),
                ]},
            })
        stats = sections['Key Statistics'][0]
        nav = Decimal(_decimal(stats['EndingNAV']))
        total = sum((Decimal(row['base_value']) for row in holdings + cash), Decimal(0))
        if abs(total - nav) > Decimal('0.10'):
            raise ValueError('Holdings and cash do not reconcile to ending NAV within 0.10 base currency.')
        daily = []
        for row in sections.get('Time Period Benchmark Comparison', []):
            benchmarks = {row[f'BM{i}']: _decimal(row[f'BM{i}Return']) for i in (1, 2, 3)}
            if 'SPXTR' not in benchmarks:
                raise ValueError('Daily history needs the SPXTR total-return benchmark.')
            day = datetime.strptime(row['Date'], '%m/%d/%y').date().isoformat()
            if not start <= day <= end:
                raise ValueError('Daily return outside the report period.')
            daily.append({'date': day, 'return_pct': float(_decimal(row['ConsolidatedReturn'])),
                          'benchmark_return_pct': float(benchmarks['SPXTR'])})
        if len({row['date'] for row in daily}) != len(daily):
            raise ValueError('Duplicate daily return dates in report.')
        if not holdings:
            raise ValueError('No non-cash positions in report.')
        return {
            'as_of': end, 'period_start': start, 'base_currency': currency,
            'holdings': holdings, 'cash': cash, 'performance': performance, 'trade_summary': trades,
            'daily_returns': sorted(daily, key=lambda row: row['date']), 'key_statistics': stats,
            'reported_risk': sections.get('Risk Measures Benchmark Comparison', []),
            'corporate_actions': sections.get('Corporate Actions', []),
            'source_kind': 'IBKR PortfolioAnalyst daily CSV',
            'nav_reconciliation_difference': str(total - nav),
        }
    except (KeyError, IndexError, InvalidOperation) as exc:
        raise ValueError('Missing or invalid required PortfolioAnalyst CSV fields.') from exc


def import_ibkr_csv(data: bytes, database: str | Path | None = None) -> str:
    """Persist one reconciled CSV snapshot; overlapping reports remain separate snapshots."""
    return _save_snapshot(parse_ibkr_csv(data), database)


def portfolio_config(snapshot: dict) -> dict:
    """Build alert-compatible positions without inventing execution prices or dates."""
    return {
        'name': 'IBKR portfolio', 'as_of': snapshot['as_of'], 'period_start': snapshot['period_start'],
        'base_currency': snapshot['base_currency'],
        'source': snapshot.get('source_kind', 'IBKR PortfolioAnalyst'),
        'imported_at': snapshot.get('imported_at'),
        'positions': [{
            'ticker': row['symbol'], 'quantity': row['quantity'], 'currency': row['currency'],
            'side': row['side'], 'asset': row['asset'], 'sector': row['sector'],
            'snapshot_date': snapshot['as_of'], 'snapshot_price': row['close_price'],
            'cost_basis': row['cost_basis'], 'base_value': row['base_value'],
            'average_cost': str(Decimal(row['cost_basis']) / Decimal(row['quantity'])) if Decimal(row['quantity']) else None,
        } for row in snapshot['holdings']],
        'cash': snapshot.get('cash', []), 'trade_summary': snapshot['trade_summary'],
        'trade_summary_note': 'Period aggregates, not executions. Individual trade dates and fill prices are unavailable.',
    }


def portfolio_return_summary(snapshot: dict) -> dict:
    """Actual reported daily TWR against SPXTR; beta reflects changing historical holdings."""
    import pandas as pd
    from .tools import _stock_market_comparison

    daily = pd.DataFrame(snapshot.get('daily_returns', []))
    if daily.empty:
        return {'error': 'This snapshot has no daily portfolio return history.'}
    daily.index = pd.to_datetime(daily['date'])
    market, actual = daily['benchmark_return_pct'], daily['return_pct']
    variance = market.var(ddof=1)
    if len(daily) < 60 or variance <= 1e-12:
        return {'error': 'Need at least 60 paired daily returns with varying benchmark returns.'}
    daily['portfolio_cumulative_pct'] = ((1 + actual / 100).cumprod() - 1) * 100
    daily['benchmark_cumulative_pct'] = ((1 + market / 100).cumprod() - 1) * 100
    return {
        'beta': float(actual.cov(market) / variance),
        'correlation': float(actual.corr(market)), 'sample_size': len(daily),
        'daily': daily.to_dict('records'),
        'gap_drawdown': portfolio_gap_drawdown(daily.to_dict('records')),
        'latest_session': _stock_market_comparison(actual, market, daily.index[-1], len(daily)),
    }


def portfolio_gap_drawdown(daily: list[dict]) -> dict:
    """Explain the arithmetic cumulative-return gap's fall from its report peak."""
    if not daily:
        return {'error': 'No reported daily returns.'}
    gap = lambda row: row['portfolio_cumulative_pct'] - row['benchmark_cumulative_pct']
    peak, end = max(daily, key=gap), daily[-1]
    p0, b0 = 1 + peak['portfolio_cumulative_pct'] / 100, 1 + peak['benchmark_cumulative_pct'] / 100
    p1, b1 = 1 + end['portfolio_cumulative_pct'] / 100, 1 + end['benchmark_cumulative_pct'] / 100
    return {
        'peak_date': peak['date'], 'end_date': end['date'],
        'peak_gap_pp': gap(peak), 'latest_gap_pp': gap(end), 'change_pp': gap(end) - gap(peak),
        'portfolio_return_since_peak_pct': (p1 / p0 - 1) * 100 if p0 > 0 else None,
        'benchmark_return_since_peak_pct': (b1 / b0 - 1) * 100 if b0 > 0 else None,
        'relative_wealth_change_pct': ((p1 / p0) / (b1 / b0) - 1) * 100 if p0 > 0 and b0 > 0 and b1 > 0 else None,
    }


def portfolio_history_with_estimates(snapshot: dict, prices: dict) -> dict:
    """Extend reported TWR using unchanged quantities and subsequent price returns.

    Forward estimates include no trades, fees, dividends, accrual or FX changes.
    The benchmark extension uses the price index, following reported SPXTR history.
    """
    summary = portfolio_return_summary(snapshot)
    if summary.get('error'):
        return summary
    replay = portfolio_gap_replay(snapshot, prices)
    if replay.get('error'):
        return replay
    if replay['daily'][0]['date'] != snapshot['as_of']:
        return {'error': 'Forward estimate needs prices on the holdings snapshot date.'}
    actual = summary['daily']
    anchor = actual[-1]
    if anchor['date'] != snapshot['as_of']:
        return {'error': 'Reported daily returns do not reach the snapshot date.'}
    daily = [dict(row, is_estimate=False) for row in actual]
    nav = float(snapshot['key_statistics']['EndingNAV'])
    for row in replay['daily'][1:]:
        p_factor = 1 + row['portfolio_pnl'] / replay['starting_capital']
        b_factor = 1 + row['benchmark_pnl'] / replay['starting_capital']
        daily.append({
            'date': row['date'], 'is_estimate': True,
            'portfolio_cumulative_pct': ((1 + anchor['portfolio_cumulative_pct'] / 100) * p_factor - 1) * 100,
            'benchmark_cumulative_pct': ((1 + anchor['benchmark_cumulative_pct'] / 100) * b_factor - 1) * 100,
            'estimated_nav': nav + row['portfolio_pnl'],
        })
    return {**summary, 'daily': daily, 'gap_drawdown': portfolio_gap_drawdown(daily)}


def estimate_snapshot_day_pnl(snapshot: dict, comparison: dict) -> dict:
    """Price-only daily P&L assuming all snapshot quantities stay fixed after its date.

    Requires complete same-session USD price coverage. Cash is held constant.
    This is a scenario, not reconstructed actual trading, fees, dividends, or FX.
    """
    if comparison.get('date', '') <= snapshot['as_of']:
        return {'error': 'Fixed-holdings daily estimate starts after the snapshot date.'}
    if snapshot['base_currency'] != 'USD' or any(row['currency'] != 'USD' for row in snapshot['holdings'] + snapshot.get('cash', [])):
        return {'error': 'Daily estimate currently requires USD holdings and cash.'}
    prices = {row['ticker']: row for row in comparison.get('stocks', [])}
    missing = sorted({row['symbol'] for row in snapshot['holdings']} - prices.keys())
    if missing:
        return {'error': 'Incomplete price coverage: ' + ', '.join(missing)}
    rows = []
    for holding in snapshot['holdings']:
        price = prices[holding['symbol']]
        if price.get('date') != comparison['date'] or 'previous_close' not in price or 'close' not in price:
            return {'error': 'Missing matching dated prices for ' + holding['symbol']}
        quantity = float(holding['quantity'])
        if holding['side'] == 'SHORT':
            quantity = -abs(quantity)
        previous_value = quantity * price['previous_close']
        rows.append({
            'ticker': holding['symbol'], 'quantity': quantity, 'previous_value': previous_value,
            'pnl': quantity * (price['close'] - price['previous_close']),
            'expected_pnl': previous_value * price['expected_return_pct'] / 100,
            'beta': price['beta'],
        })
    prior_nav = sum(row['previous_value'] for row in rows) + sum(float(row['base_value']) for row in snapshot.get('cash', []))
    if prior_nav <= 0:
        return {'error': 'Prior scenario NAV must be positive.'}
    pnl = sum(row['pnl'] for row in rows)
    benchmark_pnl = prior_nav * comparison['benchmark_return_pct'] / 100
    return {
        'date': comparison['date'], 'holdings_as_of': snapshot['as_of'], 'previous_nav': prior_nav,
        'pnl': pnl, 'return_pct': pnl / prior_nav * 100, 'benchmark_pnl': benchmark_pnl,
        'vs_index_pnl': pnl - benchmark_pnl,
        'expected_pnl': sum(row['expected_pnl'] for row in rows),
        'weighted_beta': sum(row['previous_value'] * row['beta'] for row in rows) / prior_nav,
        'positions': sorted(rows, key=lambda row: row['pnl']),
    }


def current_position_period_contributions(statement: dict, comparison: dict) -> dict:
    """Window P&L for remaining shares with provable exposure dates, using one pre-window beta fit.

    Unchanged positions can use the window's starting close. Otherwise only
    certified remaining buys enter, at their actual commission-inclusive basis.
    Index/model alternatives start new buys at that date's close (no intraday
    index fill is available). Sold shares are excluded. Average daily dollar
    contributions divide cumulative window P&L by the number of sessions.
    """
    rows = {row['ticker']: row for row in comparison['stocks']}
    missing = {row['symbol'] for row in statement['holdings']} - rows.keys()
    if missing:
        return {'error': 'Need complete current-holding quote coverage: ' + ', '.join(sorted(missing))}
    start, end = comparison['period_start'], comparison['date']
    n = comparison['window_sessions']
    divisor = n if comparison['aggregation'] == 'average_daily' else 1
    index_closes = {row['date']: row['close'] for row in comparison['benchmark_daily']}
    index_closes[start] = comparison['benchmark_start_close']
    analysis = current_position_analysis(statement)
    values = {row['symbol']: float(row['quantity']) * rows[row['symbol']]['close'] for row in statement['holdings']}
    gross = sum(abs(value) for value in values.values())
    nav = sum(values.values()) + float(statement['cashflow']['Ending Value']) - sum(float(row['value']) for row in statement['holdings'])
    if nav <= 0:
        return {'error': 'Current estimated NAV must be positive.'}
    positions, excluded = [], []
    for holding in analysis['positions']:
        symbol = holding['symbol']
        market = rows[symbol]
        unchanged = start >= statement['as_of'] or (
            not any(row['symbol'] == symbol and row['date'] > start for row in statement['trades'])
            and not any(row['symbol'] == symbol and row['date'] > start for row in statement['corporate_actions']))
        if unchanged:
            lots = [{'date': start, 'quantity': holding['quantity'],
                     'capital': holding['quantity'] * market['start_close']}]
            proof = 'Unchanged over window'
        elif holding['lots']:
            lots = [{'date': max(lot['date'], start), 'quantity': float(lot['quantity']),
                     'capital': float(lot['quantity']) * market['start_close'] if lot['date'] <= start else float(lot['basis'])}
                    for lot in holding['lots'] if lot['date'] <= end]
            proof = 'Verified remaining buys'
        else:
            excluded.append({'ticker': symbol, 'reason': 'Remaining lots unresolved after trades within / after this window'})
            continue
        pnl = index_pnl = expected_pnl = capital = 0.
        for lot in lots:
            if lot['date'] not in index_closes:
                return {'error': 'Missing purchase-date index close for ' + symbol}
            basis = lot['capital']
            model_factor = 1.
            for day in market['daily']:
                if day['date'] > lot['date']:
                    model_factor *= 1 + day['expected_return_pct'] / 100
            pnl += lot['quantity'] * market['close'] - basis
            index_pnl += basis * (index_closes[end] / index_closes[lot['date']] - 1)
            expected_pnl += basis * (model_factor - 1)
            capital += abs(basis)
        positions.append({'ticker': symbol, 'weight_pct': abs(values[symbol]) / gross * 100 if gross else 0,
            'pnl': pnl / divisor, 'vs_index_pnl': (pnl - index_pnl) / divisor,
            'vs_beta_pnl': (pnl - expected_pnl) / divisor,
            'vs_index_current_nav_pp': (pnl - index_pnl) / divisor / nav * 100,
            'vs_beta_current_nav_pp': (pnl - expected_pnl) / divisor / nav * 100,
            'exposure_proof': proof, 'capital_exposed': capital})
    return {'period_start': start, 'date': end, 'window_sessions': n,
            'aggregation': comparison['aggregation'], 'positions': positions, 'excluded': excluded,
            'current_nav': nav, 'covered_weight_pct': sum(row['weight_pct'] for row in positions),
            'pnl': sum(row['pnl'] for row in positions),
            'vs_index_pnl': sum(row['vs_index_pnl'] for row in positions),
            'vs_beta_pnl': sum(row['vs_beta_pnl'] for row in positions)}


def partition_replay_contributors(replay: dict, top_n: int = 5, basis: str = 'Relative to S&P 500') -> dict:
    """Partition holdings into top winners, top losers and the remaining holdings.

    Membership uses final contribution over the selected period and stays fixed
    over time. Neutral means outside the top groups, not a statistical threshold.
    """
    field = 'components' if basis == 'Relative to S&P 500' else 'absolute_components'
    values = replay['daily'][-1][field]
    ranked = sorted(values, key=lambda symbol: abs(values[symbol]), reverse=True)
    positive = [symbol for symbol in ranked if values[symbol] > 1e-8][:top_n]
    negative = [symbol for symbol in ranked if values[symbol] < -1e-8][:top_n]
    top = set(positive + negative)
    return {'Positive': positive, 'Negative': negative,
            'Neutral': [symbol for symbol in ranked if symbol not in top]}


def portfolio_gap_replay(snapshot: dict, price_report: dict) -> dict:
    """Decompose a hypothetical fixed-quantity portfolio's dollar gap to an index.

    Each stock contributes q*(P_t-P_0) minus q*P_0*(index_t/index_0-1).
    Cash contributes minus its starting balance times the index return. The sum
    therefore equals portfolio P&L minus index P&L on the same starting capital.
    This is a replay of snapshot quantities, not attribution of actual trades.
    """
    if price_report.get('error'):
        return {'error': price_report['error']}
    balances = snapshot['holdings'] + snapshot.get('cash', [])
    if snapshot['base_currency'] != 'USD' or any(row['currency'] != 'USD' for row in balances):
        return {'error': 'Gap replay currently requires USD holdings and cash.'}
    prices = price_report.get('prices', [])
    if len(prices) < 2:
        return {'error': 'Need at least two daily price records.'}
    benchmark = price_report['benchmark']
    base = prices[0]['prices']
    quantities: dict[str, float] = {}
    for holding in snapshot['holdings']:
        quantity = float(holding['quantity'])
        if holding['side'] == 'SHORT':
            quantity = -abs(quantity)
        quantities[holding['symbol']] = quantities.get(holding['symbol'], 0) + quantity
    cash = sum(float(row['base_value']) for row in snapshot.get('cash', []))
    try:
        capital = cash + sum(quantity * base[symbol] for symbol, quantity in quantities.items())
        if capital <= 0:
            return {'error': 'Replay starting capital must be positive.'}
        daily = []
        for row in prices:
            values = row['prices']
            required = [*quantities, benchmark]
            if any(not 0 < float(values[symbol]) < float('inf') for symbol in required):
                return {'error': 'Replay contains missing or invalid prices.'}
            index_return = values[benchmark] / base[benchmark] - 1
            components = {
                symbol: quantity * (values[symbol] - base[symbol]) - quantity * base[symbol] * index_return
                for symbol, quantity in quantities.items()
            }
            components['Cash balance'] = -cash * index_return
            pnl = sum(quantity * (values[symbol] - base[symbol]) for symbol, quantity in quantities.items())
            daily.append({
                'date': row['date'], 'components': components, 'net_gap': sum(components.values()),
                'absolute_components': {**{symbol: quantity * (values[symbol] - base[symbol])
                                          for symbol, quantity in quantities.items()}, 'Cash balance': 0.0},
                'portfolio_pnl': pnl, 'benchmark_pnl': capital * index_return,
            })
    except (KeyError, ZeroDivisionError, TypeError):
        return {'error': 'Replay requires complete benchmark and holding prices.'}
    return {'daily': daily, 'starting_capital': capital, 'holdings_as_of': snapshot['as_of'],
            'benchmark': benchmark, 'source': price_report.get('source'), 'fetched_at': price_report.get('fetched_at')}


def import_ibkr_pdf(data: bytes, database: str | Path | None = None) -> str:
    """Atomically save a snapshot. Identical report data import only once."""
    snapshot = parse_ibkr_pdf(data)
    return _save_snapshot(snapshot, database)


def _save_snapshot(snapshot: dict, database: str | Path | None = None) -> str:
    payload = json.dumps({k: v for k, v in snapshot.items() if k != 'imported_at'}, sort_keys=True, ensure_ascii=False)
    digest = sha256(payload.encode()).hexdigest()
    path = _database_path(database)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT, 0o600))
    with closing(sqlite3.connect(path, timeout=15)) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS snapshots ("
            "id INTEGER PRIMARY KEY, digest TEXT NOT NULL UNIQUE, as_of TEXT NOT NULL, payload TEXT NOT NULL, imported_at TEXT)"
        )
        if 'imported_at' not in {row[1] for row in db.execute('PRAGMA table_info(snapshots)')}:
            db.execute('ALTER TABLE snapshots ADD COLUMN imported_at TEXT')
        imported_at = datetime.now(timezone.utc).isoformat(timespec='seconds')
        inserted = db.execute(
            "INSERT INTO snapshots (digest, as_of, payload, imported_at) VALUES (?, ?, ?, ?) ON CONFLICT(digest) DO NOTHING",
            (digest, snapshot["as_of"], payload, imported_at),
        ).rowcount
        if not inserted:
            db.execute('UPDATE snapshots SET imported_at = ? WHERE digest = ?', (imported_at, digest))
        snapshot['imported_at'] = imported_at
    if not inserted:
        return f"Portfolio snapshot for {snapshot['as_of']} is already saved."
    return (
        f"Saved IBKR portfolio snapshot for {snapshot['as_of']}. "
        f"{len(snapshot['holdings'])} positions, {len(snapshot['performance'])} performance rows, "
        f"{len(snapshot['trade_summary'])} trade summary rows. Use /holdings or /pnl."
    )


def latest_snapshot(database: str | Path | None = None) -> dict | None:
    path = _database_path(database)
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=15)) as db:
        table = db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'snapshots'").fetchone()
        if not table:
            return None
        has_import_date = 'imported_at' in {column[1] for column in db.execute('PRAGMA table_info(snapshots)')}
        fields = 'payload, imported_at' if has_import_date else 'payload'
        row = db.execute(f"SELECT {fields} FROM snapshots ORDER BY as_of DESC, id DESC LIMIT 1").fetchone()
    return dict(json.loads(row[0]), imported_at=row[1] if has_import_date else None) if row else None


def format_portfolio(view: str, database: str | Path | None = None) -> str:
    snapshot = latest_snapshot(database)
    activity = latest_activity_statement(database)
    if view == 'trades':
        if not activity:
            return 'Import an IBKR Activity Statement PDF to see dated trades.'
        rows = activity_trade_log(activity)
        lines = [f"IBKR stock/ETF trade rows · {activity['period_start']} to {activity['as_of']} · USD"]
        lines.extend(f"{row['Time']}  {row['Ticker']}  {row['Side']} {row['Shares']} @ {row['Price']}  "
                     f"commission {row['Commission']}  realised {row['Realised P&L']}" for row in rows)
        return '\n'.join(lines)
    if activity and (not snapshot or activity['as_of'] >= snapshot['as_of']):
        snapshot = activity_holdings_snapshot(activity, snapshot)
    if snapshot is None:
        return "No saved portfolio. Import an IBKR report first."
    currency = snapshot["base_currency"]
    as_of = snapshot["as_of"]
    if view == "holdings":
        positions = sorted(snapshot["holdings"], key=lambda row: abs(Decimal(row["base_value"])), reverse=True)
        lines = [f"IBKR holdings as of {as_of} · {len(positions)} positions"]
        for row in positions:
            lines.append(
                f"{row['symbol']} {row['side'].lower()} · qty {row['quantity']} · "
                f"value {Decimal(row['base_value']):,.2f} {currency} · "
                f"unrealized {Decimal(row['unrealized_pnl']):+,.2f} {row['currency']}"
            )
    elif view == "pnl":
        performance = snapshot["performance"]
        lines = [f"IBKR performance by symbol · {snapshot['period_start']} to {as_of} · {currency}"]
        for field in ("realized_pnl", "unrealized_pnl"):
            label = field.split("_", 1)[0].capitalize()
            ranked = sorted(performance, key=lambda row: Decimal(row[field]), reverse=True)
            lines.append(f"\n{label} P&L · largest gains")
            lines.extend(f"{row['symbol']}  {Decimal(row[field]):+,.2f}"
                         for row in [row for row in ranked if Decimal(row[field]) > 0][:5])
            lines.append(f"{label} P&L · largest losses")
            lines.extend(f"{row['symbol']}  {Decimal(row[field]):+,.2f}"
                         for row in [row for row in reversed(ranked) if Decimal(row[field]) < 0][:5])
    else:
        raise ValueError("Choose holdings, trades or pnl.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", help="Override PORTFOLIO_DB_PATH.")
    commands = parser.add_subparsers(dest="command", required=True)
    importer = commands.add_parser("import")
    importer.add_argument("report", type=Path, help='PortfolioAnalyst PDF or CSV')
    importer.add_argument('--config', type=Path, help='Write private alert-compatible portfolio JSON')
    activity = commands.add_parser('import-activity', help='Import a full-period USD Activity Statement PDF')
    activity.add_argument('report', type=Path)
    activity.add_argument('--config', type=Path, help='Update the private alert-compatible portfolio JSON')
    commands.add_parser("holdings")
    commands.add_parser('trades', help='List dated stock/ETF trades in the latest Activity Statement')
    commands.add_parser("pnl")
    args = parser.parse_args()
    try:
        if args.command in {'import', 'import-activity'}:
            with args.report.open("rb") as source:
                data = source.read(MAX_PDF_BYTES + 1)
            if args.command == 'import-activity':
                snapshot = import_activity_statement(data, args.db)
                config = activity_portfolio_config(snapshot, latest_snapshot(args.db))
                print(f"Saved Activity Statement through {snapshot['as_of']}: {len(snapshot['trades'])} dated stock trade rows, {len(snapshot['holdings'])} current positions.")
            else:
                snapshot = parse_ibkr_csv(data) if args.report.suffix.lower() == '.csv' else parse_ibkr_pdf(data)
                print(_save_snapshot(snapshot, args.db))
                config = portfolio_config(snapshot)
            if args.config:
                args.config.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                payload = json.dumps(config, indent=2)
                with os.fdopen(os.open(args.config, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as handle:
                    handle.write(payload + '\n')
                print(f'Saved portfolio configuration to {args.config}.')
        else:
            print(format_portfolio(args.command, args.db))
    except (OSError, sqlite3.Error):
        parser.exit(1, "Could not read the PDF or access the portfolio database.\n")
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
