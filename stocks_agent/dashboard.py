"""Run: uv run --extra dashboard python -m streamlit run stocks_agent/dashboard.py."""

from datetime import datetime, timedelta
import os
import re
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from stocks_agent.charts import (
    market_distribution_figure,
    market_gauge_figure,
    market_returns_figure,
    market_snapshot_figure,
    render_market_snapshot_png,
    stock_comparison_figure,
    portfolio_gap_figure,
    current_positions_figure,
    activity_nav_figure,
    period_contribution_figure,
)
from stocks_agent.portfolio import (
    latest_snapshot, portfolio_return_summary, estimate_snapshot_day_pnl, portfolio_gap_replay,
    portfolio_history_with_estimates, latest_activity_statement, activity_summary,
    current_position_analysis, current_open_lot_history,
    activity_holdings_snapshot, activity_trade_log,
    current_position_period_contributions,
)
from stocks_agent.portfolio_alert import load_configured_portfolio
from stocks_agent.tools import get_market_daily_gauge, get_stock_market_comparison, get_daily_close_series

PORTFOLIO_VIEWS = ['Unrealised · current holdings', 'Realised · sales', 'Income & fees', 'NAV reconciliation', 'Trade log']


@st.cache_data(ttl=300, show_spinner=False)
def load_gauge(sessions: int, history_years: int, as_of: str) -> dict:
    report = get_market_daily_gauge(
        sessions=sessions, history_years=history_years, as_of=as_of, include_distribution=True,
    )
    if report.get('error'):
        # Failed requests should be retried instead of being cached for five minutes.
        raise ValueError(report['error'])
    return report


@st.cache_data(ttl=300, show_spinner=False)
def load_comparison(tickers: tuple[str, ...], as_of: str, lookback: int,
                    window_sessions: int = 1, aggregation: str = 'cumulative') -> dict:
    report = get_stock_market_comparison(list(tickers), as_of=as_of, lookback_sessions=lookback,
                                         window_sessions=window_sessions, aggregation=aggregation)
    if report.get('error'):
        raise ValueError(report['error'])
    return report


@st.cache_data(ttl=300, show_spinner=False)
def load_replay_prices(tickers: tuple[str, ...], start: str, end: str) -> dict:
    result = get_daily_close_series(list(tickers), start, end)
    if result.get('error'):
        raise ValueError(result['error'])
    return result


def show_gap_replay(snapshot: dict, as_of: str | None = None) -> None:
    with st.expander('Optional scenario · fixed holdings replay', expanded=False):
        st.warning(
            f"This replays your {snapshot['as_of']} quantities unchanged over the selected period. "
            'This hypothetical scenario ignores actual purchase and sale dates. It does not explain the actual historical portfolio line. '
            'Uses price returns, excluding dividends, fees, FX, trades and cash flows.'
        )
        today = datetime.now(ZoneInfo('America/New_York')).date()
        report_date = datetime.fromisoformat(snapshot['as_of']).date()
        view_date = datetime.fromisoformat(as_of).date() if as_of else report_date
        if as_of and st.session_state.get('gap_market_view_date') != as_of:
            previous = st.session_state.get('gap_replay_period')
            if previous and previous[0] < as_of:
                st.session_state['gap_replay_period'] = (previous[0], as_of)
            st.session_state['gap_market_view_date'] = as_of
        actual = portfolio_return_summary(snapshot)
        drawdown = actual.get('gap_drawdown')
        if drawdown and drawdown['peak_date'] < drawdown['end_date']:
            if st.button('Replay from reported gap peak'):
                st.session_state['gap_replay_period'] = (drawdown['peak_date'], view_date.isoformat())
        saved = st.session_state.get('gap_replay_period')
        default_span = tuple(datetime.fromisoformat(day).date() for day in saved) if saved else (view_date - timedelta(days=31), view_date)
        with st.form('gap_replay_range'):
            span = st.date_input('Replay date range', value=default_span, max_value=today)
            build = st.form_submit_button('Build stacked gap chart')
        if build:
            if len(span) != 2 or span[0] >= span[1]:
                st.error('Select a start and end date.')
            else:
                st.session_state['gap_replay_period'] = (span[0].isoformat(), span[1].isoformat())
        period = st.session_state.get('gap_replay_period')
        if not period:
            st.caption('Build the chart to fetch daily closes for all imported holdings from Yahoo Finance.')
            return
        try:
            with st.spinner('Loading prices and calculating contributions…'):
                tickers = tuple(dict.fromkeys(row['symbol'] for row in snapshot['holdings']))
                replay = portfolio_gap_replay(snapshot, load_replay_prices(tickers, *period))
                if replay.get('error'):
                    raise ValueError(replay['error'])
        except Exception as exc:
            st.error(str(exc))
            return
        count = st.slider('Top contributors per group', 1, 15, 5)
        units = st.radio('Stack units', ['USD', 'Percentage points'], horizontal=True)
        basis = st.radio('Growth basis', ['Relative to S&P 500', 'Absolute growth'], horizontal=True)
        view = st.radio('Contributor view', ['Separate positive / negative', 'All', 'Positive only', 'Negative only', 'Neutral only'], horizontal=True)
        st.caption(
            'Groups are classified by the final contribution over the selected period, so membership stays fixed over time. '
            'Relative mode subtracts the index return on the same starting capital: a falling stock can contribute positively if it falls less than the index. '
            'The separate view shows the top winners and losers above, with all remaining holdings in the neutral chart below. '
            'Neutral means outside the top groups, including small positive and negative contributions. The three groups do not overlap. '
            'The dark line sums each displayed group. Percentage points measure contributions to portfolio return. '
            'Legend clicks hide colours without recalculating the total.'
        )
        figures = []
        if view == 'Separate positive / negative':
            with st.container(key='replay_contributor_charts'):
                for column, cohort in zip(st.columns(2), ['Positive', 'Negative']):
                    with column:
                        figure = portfolio_gap_figure(replay, count, units, basis, cohort, include_remainder=False)
                        figures.append(figure)
                        st.plotly_chart(figure, width='stretch', theme=None, config={'displaylogo': False})
            neutral = portfolio_gap_figure(replay, count, units, basis, 'Neutral')
            figures.append(neutral)
            st.plotly_chart(neutral, width='stretch', theme=None, config={'displaylogo': False})
        else:
            cohort = {'All': 'All', 'Positive only': 'Positive', 'Negative only': 'Negative', 'Neutral only': 'Neutral'}[view]
            figure = portfolio_gap_figure(replay, count, units, basis, cohort)
            figures.append(figure)
            st.plotly_chart(figure, width='stretch', theme=None, config={'displaylogo': False})
        last = replay['daily'][-1]
        drivers = pd.DataFrame([
            {'Holding': symbol, 'Relative contribution (USD)': value,
             'Absolute growth (USD)': last['absolute_components'][symbol]}
            for symbol, value in last['components'].items()
        ]).sort_values('Relative contribution (USD)')
        with st.expander('Ranked contributors over this replay period'):
            st.dataframe(drivers, hide_index=True, width='stretch')
        if last['date'] == today.isoformat():
            st.info('The latest price bar is dated today in New York and may be incomplete or delayed.')
        a, b, c = st.columns(3)
        a.metric('Replay portfolio P&L', f"${last['portfolio_pnl']:+,.0f}")
        b.metric('Index investment P&L', f"${last['benchmark_pnl']:+,.0f}")
        c.metric('Net gap', f"${last['net_gap']:+,.0f}")
        st.caption(f"Starting capital ${replay['starting_capital']:,.2f} · Holdings dated {snapshot['as_of']} · Retrieved {replay['fetched_at']}")
        export = '<!doctype html><html><head><meta charset="utf-8"><title>Fixed holdings replay</title></head><body>'
        export += f"<p>Fixed {snapshot['as_of']} quantities. {basis}. {period[0]} to {period[1]}. Historical trades are not reconstructed.</p>"
        export += ''.join(fig.to_html(full_html=False, include_plotlyjs=(index == 0)) for index, fig in enumerate(figures))
        export += '</body></html>'
        st.download_button('Download interactive gap chart', export, 'portfolio-gap-replay.html', 'text/html')


def _portfolio_defaults() -> tuple[str, str]:
    snapshot = _current_holdings()
    if snapshot:
        eligible = [
            row['symbol'] for row in snapshot['holdings']
            if row['currency'] == 'USD' and row['asset'].lower() in {'stocks', 'stock', 'etfs', 'etf'}
        ]
        return ', '.join(dict.fromkeys(eligible)), (
            f"USD stock/ETF symbols from your saved IBKR snapshot dated {snapshot['as_of']}. "
            'Check that these are still your current holdings. Other currencies and asset classes are omitted.'
        )
    portfolio = load_configured_portfolio()
    configured = bool(os.getenv('PORTFOLIO_PATH') or os.getenv('PORTFOLIO_JSON'))
    return ', '.join(position['ticker'] for position in portfolio['positions']), (
        'Symbols from your configured portfolio.' if configured else
        'Example tickers only; no saved local IBKR portfolio was found. Replace these with your holdings.'
    )


def _current_holdings() -> dict | None:
    snapshot = latest_snapshot()
    activity = latest_activity_statement()
    if activity and (not snapshot or activity['as_of'] >= snapshot['as_of']):
        return activity_holdings_snapshot(activity, snapshot)
    return snapshot


def show_activity_portfolio(as_of: str, view: str | None = None) -> None:
    statement = latest_activity_statement()
    if not statement:
        return
    if view is None:
        view = st.sidebar.radio('Portfolio view', PORTFOLIO_VIEWS, key='portfolio_view')
    # Preserve the sales filter when its widget is temporarily absent on another view.
    if 'realized_sales_scope' in st.session_state:
        st.session_state['realized_sales_scope'] = st.session_state['realized_sales_scope']
    st.subheader('Trade log' if view == 'Trade log' else 'Your portfolio · realised, unrealised & income')
    st.caption(
        f"IBKR Activity Statement: {statement['period_start']} to {statement['as_of']} · "
        f"Imported {statement.get('imported_at', 'not recorded')} · Holdings assumed unchanged after {statement['as_of']}. "
        'Reimport when you buy, sell, transfer or change quantities.'
    )
    if view == 'Trade log':
        trades = statement['trades']
        st.caption(f"{len(trades)} IBKR stock/ETF rows through {statement['as_of']} · "
                   f"Last recorded trade {max(row['date'] for row in trades)} · USD · Newest first")
        symbol = st.selectbox('Trade ticker', ['All tickers', *sorted({row['symbol'] for row in trades})])
        side = st.radio('Trade side', ['All', 'Buy', 'Sell'], horizontal=True)
        rows = activity_trade_log(statement, '' if symbol == 'All tickers' else symbol, side)
        if not rows:
            st.info('No trades match these filters.')
            return
        table = pd.DataFrame(rows)
        st.caption(f"{len(rows)} matching rows · IBKR can group partial fills. Sales include shares of tickers still held.")
        st.dataframe(table, hide_index=True, width='stretch')
        st.download_button('Download filtered trade log', table.to_csv(index=False),
                           f"trades-{statement['period_start']}-{statement['as_of']}.csv", 'text/csv')
        return
    exclude_voo = view == PORTFOLIO_VIEWS[1] and st.session_state.get('realized_sales_scope') == 'Exclude VOO'
    totals = activity_summary(statement, ['VOO'] if exclude_voo else None)
    analysis = current_position_analysis(statement, metadata=latest_snapshot())
    if as_of > statement['as_of']:
        try:
            tickers = tuple(row['symbol'] for row in statement['holdings'])
            analysis = current_position_analysis(statement, load_replay_prices(tickers, statement['as_of'], as_of), latest_snapshot())
        except Exception as exc:
            st.warning(f'Could not update current positions through {as_of}: {exc}. Showing statement valuations.')
    a, b, c, d = st.columns(4)
    a.metric(f"Realised{' ex VOO' if exclude_voo else ''} · through {statement['as_of']}", f"${totals['realized_all_assets']:+,.2f}")
    b.metric(f"Unrealised · {analysis['as_of']}" + (' · estimate' if analysis['is_estimate'] else ''), f"${analysis['unrealized_pnl']:+,.2f}")
    c.metric('Stock lending · cash paid', f"${totals['lending_paid']:,.2f}")
    d.metric('Commissions + advisory fees', f"${totals['commissions'] + totals['advisor_fees']:,.2f}")
    st.caption('All figures USD. Realised = gains booked on sales in the report period; unrealised = remaining positions versus original cost, including carry-in cost. These are not components of the YTD TWR percentage.')
    if statement.get('reported_twr_pct') is not None:
        st.markdown(f"**IBKR YTD time-weighted return through {statement['as_of']}: {float(statement['reported_twr_pct']):+.2f}%** · Reported NAV **${float(statement['cashflow']['Ending Value']):,.2f}**")
        if analysis['is_estimate']:
            source_value = sum(float(row['value']) for row in statement['holdings'])
            nav = float(statement['cashflow']['Ending Value'])
            estimate = ((1 + float(statement['reported_twr_pct']) / 100) * (1 + (analysis['value'] - source_value) / nav) - 1) * 100
            st.caption(f"Price-only YTD TWR estimate through {analysis['as_of']}: {estimate:+.2f}%, anchored to the latest Activity Statement return. Assumes no trades, flows, fees or income after {statement['as_of']}; source TWR is rounded to two decimals.")
    st.subheader(view)
    config = {'displaylogo': False}
    if view == PORTFOLIO_VIEWS[0]:
        st.markdown(f"**{len(analysis['positions'])} current positions · prices dated {analysis['as_of']}**")
        st.caption('P&L = current signed market value minus remaining IBKR cost basis. Return on cost uses the same remaining basis; it is not a YTD or annualised return. Sold shares are excluded.')
        if analysis['is_estimate']:
            st.caption(f"Yahoo daily closes · retrieved {analysis['fetched_at']} · unchanged quantities and basis. Today’s bars may be delayed or incomplete. Dividends, lending, later fees and FX are excluded.")
        table = pd.DataFrame(analysis['positions']).drop(columns='lots')
        a, b, c = st.columns(3)
        a.metric('Remaining cost basis', f"${analysis['cost_basis']:,.2f}")
        b.metric('Position market value', f"${analysis['value']:,.2f}")
        c.metric('Remaining-lot dates verified', f"{analysis['verified_positions']} / {len(table)}")
        cuts = {'Ticker': 'symbol', 'Sector': 'sector', 'Stocks / ETFs': 'asset', 'Gains / losses': 'gain_loss', 'Purchase-date coverage': 'date_status'}
        cut = st.selectbox('Unrealised breakdown', list(cuts))
        side = st.radio('Current positions shown', ['All', 'Gains only', 'Losses only'], horizontal=True)
        shown = dict(analysis)
        shown['positions'] = [row for row in analysis['positions'] if side == 'All' or row['gain_loss'] == ('Gains' if side == 'Gains only' else 'Losses')]
        if shown['positions']:
            st.plotly_chart(current_positions_figure(shown, cuts[cut]), width='stretch', theme=None, config=config)
        with st.expander('Position size versus return on remaining cost'):
            figure = px.scatter(table, x='weight_pct', y='return_on_cost_pct', text='symbol', color='gain_loss',
                color_discrete_map={'Gains': '#26987d', 'Losses': '#dc5058', 'Flat': '#5787df'},
                hover_data=['unrealized_pnl', 'cost_basis', 'date_status'],
                labels={'weight_pct': 'Share of gross position value (%)', 'return_on_cost_pct': 'Return on remaining cost (%)'},
                title=f"Position size and unrealised return · {analysis['as_of']}")
            figure.update_traces(textposition='top center')
            figure.update_layout(template='plotly_white', paper_bgcolor='white', plot_bgcolor='white', font={'color': '#243247'}, height=550)
            figure.add_hline(y=0, line_color='#a8b4c4')
            st.plotly_chart(figure, width='stretch', theme=None, config=config)
        labels = {'symbol': 'Ticker', 'quantity': 'Quantity', 'cost_basis': 'Cost basis (USD)', 'price': 'Price (USD)',
            'value': 'Value (USD)', 'unrealized_pnl': 'Unrealised (USD)', 'return_on_cost_pct': 'Return on cost (%)',
            'weight_pct': 'Weight (%)', 'date_status': 'Remaining purchase dates', 'first_buy': 'First verified buy', 'last_buy': 'Last verified buy',
            'sector': 'Sector', 'asset': 'Asset', 'gain_loss': 'Gains / losses'}
        table = table.sort_values('unrealized_pnl').rename(columns=labels)
        st.dataframe(table, hide_index=True, width='stretch', column_config={
            **{labels[field]: st.column_config.NumberColumn(format='%.2f') for field in
               ['cost_basis', 'price', 'value', 'unrealized_pnl', 'return_on_cost_pct', 'weight_pct']},
            'Quantity': st.column_config.NumberColumn(format='%.4f'),
            'Ticker': st.column_config.TextColumn(pinned=True),
        })
        st.download_button('Download current unrealised positions', table.to_csv(index=False), f"unrealised-{analysis['as_of']}.csv", 'text/csv')
        st.info('Purchase dates are certified only when the statement starts with zero shares, every trade is an opening buy, and quantity and basis reconcile to the remaining position. Carry-in and partially sold holdings keep their exact reported basis, but their remaining-lot dates are unresolved. Open tax lots or earlier statements can complete that coverage.')
        with st.expander('Dated current buys · positive, negative & neutral history'):
            verified = [row for row in analysis['positions'] if row['lots']]
            st.caption(f"Covers {len(verified)} verified current positions only. Each buy enters on its actual trade date with its commission-inclusive cost. Unresolved holdings are excluded; sold positions are never replayed.")
            basis = st.radio('Dated history basis', ['Absolute growth', 'Relative to S&P 500'], horizontal=True)
            if basis == 'Relative to S&P 500':
                st.caption('Index alternative invests each buy’s cost at the S&P 500 close on that purchase date. Intraday index execution is unavailable, so this is a daily-close comparison. Price P&L only; dividends and lending are excluded.')
            if st.button('Build history from verified buys'):
                st.session_state['build_open_history'] = True
            if verified and st.session_state.get('build_open_history'):
                try:
                    first = min(row['first_buy'] for row in verified)
                    history = current_open_lot_history(statement, load_replay_prices(tuple(row['symbol'] for row in verified), first, max(as_of, statement['as_of'])))
                    count = st.slider('Largest dated contributors per group', 1, 10, 5)
                    with st.container(key='dated_contributor_charts'):
                        for column, cohort in zip(st.columns(2), ['Positive', 'Negative']):
                            with column:
                                figure = portfolio_gap_figure(history, count, basis=basis, cohort=cohort, include_remainder=False)
                                figure.update_yaxes(title='Unrealised vs index (USD)' if basis == 'Relative to S&P 500' else 'Unrealised P&L (USD)')
                                st.plotly_chart(figure, width='stretch', theme=None, config=config)
                    st.plotly_chart(portfolio_gap_figure(history, count, basis=basis, cohort='Neutral'), width='stretch', theme=None, config=config)
                    st.caption('Excluded until remaining tax lots are known: ' + ', '.join(history['excluded']))
                except Exception as exc:
                    st.error(f'Could not build dated current-buy history: {exc}')
    elif view == PORTFOLIO_VIEWS[1]:
        st.radio('Realised sales included', ['All sales', 'Exclude VOO'], horizontal=True, key='realized_sales_scope')
        if exclude_voo:
            st.caption(f"VOO realised P&L excluded: ${totals['excluded_realized_pnl']:+,.2f}. The total, cumulative curve and table use the same filter. Other tickers can also include gains accrued before 2026; NAV reconciliation stays unfiltered.")
        st.markdown(f"**Stock sales: ${totals['realized_stocks']:+,.2f} · Forex: ${float(statement['controls'].get('Total Forex', {}).get('realized_pnl', 0)):+,.2f}**")
        st.caption('IBKR-reported sale P&L and trade dates. Partial sales of still-held tickers are included. Commissions are already reflected in broker cost-basis P&L. This section does not simulate sold positions.')
        if totals['realized_daily']:
            figure = px.line(pd.DataFrame(totals['realized_daily']), x='date', y='cumulative_realized', labels={'date': '', 'cumulative_realized': 'Cumulative realised stock P&L (USD)'}, title='Cumulative realised stock P&L<br><sup>' + ('Excluding VOO' if exclude_voo else 'All sales') + ' · actual sale dates</sup>', line_shape='hv')
            figure.update_layout(template='plotly_white', font={'color': '#243247'}, paper_bgcolor='white', plot_bgcolor='white')
            st.plotly_chart(figure, width='stretch', theme=None, config=config)
        st.dataframe(pd.DataFrame(totals['realized_by_symbol']), hide_index=True, width='stretch',
                     column_config={'realized_pnl': st.column_config.NumberColumn('Realised (USD)', format='%.2f')})
    elif view == PORTFOLIO_VIEWS[2]:
        st.caption(f"Flows reported {statement['period_start']} to {statement['as_of']}. Lending cash paid is part of broker interest; lending accrued has different timing and is shown separately.")
        st.dataframe(pd.DataFrame([
            {'Item': 'Stock lending cash paid (included in interest)', 'USD': totals['lending_paid']},
            {'Item': 'Other interest cash paid', 'USD': totals['other_interest_paid']},
            {'Item': 'Dividends', 'USD': totals['dividends']},
            {'Item': 'Withholding tax', 'USD': totals['withholding_tax']},
            {'Item': 'Trading commissions (all assets)', 'USD': totals['commissions']},
            {'Item': 'Advisor fees', 'USD': totals['advisor_fees']},
        ]), hide_index=True, width='stretch', column_config={'USD': st.column_config.NumberColumn(format='%.2f')})
        st.metric('Stock lending earned / accrued during report', f"${totals['lending_accrued']:,.2f}")
        st.caption('Accrued lending is not added to cash paid. Cash payments can cover prior-month lending, including the previous December. Commissions are displayed for visibility, not subtracted a second time from realised/unrealised P&L.')
        if statement['lending_accruals']:
            earned = pd.DataFrame(statement['lending_accruals'])[['date', 'symbol', 'amount']]
            earned['amount'] = earned['amount'].astype(float)
            grouped = earned.groupby('symbol', as_index=False)['amount'].sum().sort_values('amount')
            figure = px.bar(grouped, x='amount', y='symbol', orientation='h', text='amount', labels={'amount': 'Lending fees earned (USD)', 'symbol': ''})
            figure.update_traces(texttemplate='$%{x:.2f}', textposition='outside', cliponaxis=False)
            figure.update_layout(template='plotly_white', font={'color': '#243247'}, paper_bgcolor='white', plot_bgcolor='white', height=max(350, 24 * len(grouped) + 100), margin={'r': 70})
            st.plotly_chart(figure, width='stretch', theme=None, config=config)
    elif view == PORTFOLIO_VIEWS[3]:
        st.metric('NAV increase excluding net deposits', f"${totals['net_gain_excluding_deposits']:+,.2f}")
        st.caption('Period economic change = ending NAV − starting NAV − net deposits. The bridge uses broker mark-to-market, income, fees and accrual changes. Cost-basis realised plus ending unrealised is a different measure because positions can carry gains or losses into January.')
        st.plotly_chart(activity_nav_figure(statement), width='stretch', theme=None, config=config)
        st.dataframe(pd.DataFrame([{'Check': key, 'Difference (USD)': float(value)} for key, value in statement['reconciliation'].items()]), hide_index=True, width='stretch')
        st.caption('Small differences reflect statement rounding. Imported PDF rows may aggregate partial fills; they are statement trade rows, not execution IDs. Identical overlapping rows are deduplicated locally.')


def show_stock_comparison(as_of: str) -> None:
    st.divider()
    st.subheader('Which stocks held up better?')
    st.markdown(
        '**Versus the index** compares actual returns. **Versus beta** compares the stock with '
        'the move its usual market sensitivity would suggest.'
    )
    try:
        defaults, source = _portfolio_defaults()
    except Exception:
        defaults, source = '', 'Could not read your local portfolio configuration. Enter tickers below.'
    st.caption(source)
    snapshot = _current_holdings()
    if snapshot and st.session_state.get('comparison_snapshot') != snapshot['as_of']:
        st.session_state['comparison_tickers'] = tuple(t.strip() for t in defaults.split(',') if t.strip())
        st.session_state['comparison_lookback'] = 252
        st.session_state['comparison_snapshot'] = snapshot['as_of']
    with st.form('stock_comparison'):
        symbols = st.text_input('US-listed USD stock tickers', value=defaults, placeholder='AAPL, NVDA, MSFT')
        lookback = st.selectbox('Beta estimation window (trading sessions)', [63, 126, 252, 504], index=2)
        submitted = st.form_submit_button('Compare stocks')
    if submitted:
        st.session_state['comparison_tickers'] = tuple(dict.fromkeys(
            ticker.upper() for ticker in re.split(r'[,\s]+', symbols.strip()) if ticker
        ))
        st.session_state['comparison_lookback'] = lookback
    mode = st.radio('Return view', ['Cumulative return', '30-session average', 'Latest session'], horizontal=True)
    window = st.selectbox('Cumulative window (trading sessions)', [5, 10, 20, 30, 60, 126, 252], index=3) if mode == 'Cumulative return' else 30 if mode == '30-session average' else 1
    aggregation = 'average_daily' if mode == '30-session average' else 'cumulative'
    tickers = st.session_state.get('comparison_tickers')
    if not tickers:
        st.info('Enter your tickers and select Compare stocks to load their daily returns.')
        return
    try:
        with st.spinner('Estimating beta from earlier sessions…'):
            report = load_comparison(tickers, as_of, st.session_state['comparison_lookback'], window, aggregation)
    except Exception as exc:
        st.error(f'Could not compare stocks. {exc}')
        return
    for error in report['errors']:
        st.warning(f"{error['ticker']}: {error['error']}")
    if not report['stocks']:
        st.info('No stocks have sufficient matching data for this window.')
        return
    period = f"{report.get('period_start', report['date'])} to {report['date']}"
    measure = 'Average daily' if aggregation == 'average_daily' else 'Daily' if window == 1 else 'Cumulative'
    st.caption(
        f"{period} · {window} trading session{'s' if window != 1 else ''} · {measure} S&P 500 return {report['benchmark_return_pct']:+.2f}% · "
        f"{report['status']} · Retrieved {report['fetched_at']}"
    )
    st.caption('Cumulative returns compound each daily move. The 30-session average is the arithmetic mean of daily percentage returns, not the cumulative return divided by 30. Beta and daily intercept are fitted before the entire measurement window.')
    snapshot = _current_holdings()
    statement = latest_activity_statement()
    contributions = None
    if snapshot:
        quotes = {row['ticker']: row for row in report['stocks']}
        if all(row['symbol'] in quotes for row in snapshot['holdings']):
            gross = sum(abs(float(row['quantity']) * quotes[row['symbol']]['close']) for row in snapshot['holdings'])
            quantities = {row['symbol']: float(row['quantity']) for row in snapshot['holdings']}
            for row in report['stocks']:
                row['weight_pct'] = abs(quantities.get(row['ticker'], 0) * row['close']) / gross * 100 if gross else 0
        if statement and 'period_start' in report:
            contributions = current_position_period_contributions(statement, report)
        elif window == 1:
            estimate = estimate_snapshot_day_pnl(snapshot, report)
            if estimate.get('error'):
                st.caption('Portfolio daily estimate: ' + estimate['error'])
            else:
                st.markdown(f"**Daily P&L estimate using fixed {snapshot['as_of']} quantities**")
                a, b, c, d = st.columns(4)
                a.metric('Estimated price P&L (USD)', f"{estimate['pnl']:+,.2f}")
                b.metric('Estimated daily return', f"{estimate['return_pct']:+.2f}%")
                c.metric('Ahead of index (USD)', f"{estimate['vs_index_pnl']:+,.2f}")
                d.metric('Ahead of beta models (USD)', f"{estimate['pnl'] - estimate['expected_pnl']:+,.2f}")
        else:
            st.caption('Import a dated Activity Statement to calculate contributions from remaining shares over this window.')
    if contributions:
        if contributions.get('error'):
            st.info('Holding contributions unavailable: ' + contributions['error'])
        elif contributions['positions']:
            st.markdown(f"**Covered holdings · {measure.lower()} price contributions · {period}**")
            a, b, c, d = st.columns(4)
            a.metric('Average daily price P&L (USD)' if aggregation == 'average_daily' else 'Window price P&L (USD)', f"{contributions['pnl']:+,.2f}")
            b.metric('Ahead of S&P 500 (USD)', f"{contributions['vs_index_pnl']:+,.2f}")
            c.metric('Ahead of beta models (USD)', f"{contributions['vs_beta_pnl']:+,.2f}")
            d.metric('Covered current holding value', f"{contributions['covered_weight_pct']:.1f}%")
            st.caption(f"{len(contributions['positions'])} / {len(statement['holdings'])} current positions have provable exposure in this window. Average daily dollars = cumulative dollar contribution / {window}; percentage returns in the scatter are averaged independently. Excludes sold shares, cash opportunity cost, dividends, lending and FX. Current holdings remain unchanged after the statement.")
            if contributions['excluded']:
                st.info('Excluded from dollar attribution until remaining lots are known: ' + ', '.join(row['ticker'] for row in contributions['excluded']))
    st.plotly_chart(stock_comparison_figure(report), width='stretch', theme=None, config={'displaylogo': False})
    st.caption('Each dot shows the stock’s return over the same window, independent of when you owned it. Bubble size is its current share of gross holding value. The contribution view below uses only provable ownership dates and position sizes.')
    if contributions and not contributions.get('error') and contributions['positions']:
        target = st.radio('Contribution reference', ['S&P 500', 'Beta model'], horizontal=True)
        field = 'vs_index_pnl' if target == 'S&P 500' else 'vs_beta_pnl'
        st.plotly_chart(period_contribution_figure(contributions, field), width='stretch', theme=None, config={'displaylogo': False})
        with st.expander('Contribution weights, dollars and coverage'):
            st.dataframe(pd.DataFrame(contributions['positions']), hide_index=True, width='stretch', column_config={
                field: st.column_config.NumberColumn(format='%.2f') for field in ['weight_pct', 'pnl', 'vs_index_pnl', 'vs_beta_pnl', 'vs_index_current_nav_pp', 'vs_beta_current_nav_pp']})
            st.caption('NAV percentage points express these dollar contributions as a share of current estimated NAV, a fixed reference for comparing size. They are not historical TWR attribution. New buys use commission-inclusive cost; index/model alternatives enter at the purchase-date close, so intraday benchmark fills are not represented.')
    table = pd.DataFrame(report['stocks'])
    table['Versus index'] = table['vs_index_pp'].map(lambda value: 'Better' if value > 1e-8 else 'Worse' if value < -1e-8 else 'In line')
    table['Versus beta'] = table['vs_beta_pp'].map(lambda value: 'Better' if value > 1e-8 else 'Worse' if value < -1e-8 else 'In line')
    if window != 1:
        table['residual_z'] = table.get('mean_daily_residual_pct')
    residual_column = 'Residual z' if window == 1 else 'Mean daily residual (%)'
    table = table.rename(columns={
        'ticker': 'Stock', 'return_pct': 'Return (%)', 'vs_index_pp': 'vs index (pp)',
        'beta': 'Beta', 'correlation': 'Correlation', 'expected_return_pct': 'Expected (%)',
        'vs_beta_pp': 'vs beta (pp)', 'residual_z': residual_column, 'sample_size': 'Fit sessions',
    })[
        ['Stock', 'Return (%)', 'Versus index', 'vs index (pp)', 'Beta', 'Correlation',
         'Expected (%)', 'Versus beta', 'vs beta (pp)', residual_column, 'Fit sessions']
    ]
    st.dataframe(table, hide_index=True, width='stretch', column_config={
        name: st.column_config.NumberColumn(format='%.2f') for name in
        ['Return (%)', 'vs index (pp)', 'Beta', 'Correlation', 'Expected (%)', 'vs beta (pp)', residual_column]
    })
    st.download_button('Download stock comparison', table.to_csv(index=False), f'stock-comparison-{window}-{aggregation}-{as_of}.csv', 'text/csv')
    with st.expander('Beta, correlation and z in plain terms'):
        st.markdown(
            '**Beta** estimates how strongly a stock usually moves with the index. **Correlation** says '
            'how consistently they move together. **Index z** measures how far the index return is from '
            'its own average in standard deviations. **Residual z** measures how unusual a stock’s '
            'move was after allowing for beta and its fitted daily alpha. Positive means better than expected.\n\n'
            'Example: index −2%, beta 2, alpha near zero → expected stock return about −4%. '
            'An actual −3% is 1 percentage point better than expected, despite being red and trailing the index.\n\n'
            'The model is fitted using earlier paired sessions only, with at least 60 observations. '
            'Expected = alpha + beta × index return. Residual z = (actual − expected) / historical '
            'residual standard deviation. This is descriptive, not a probability or trading signal. '
            'For one session, a missing z means the fitted residual variation is essentially zero. '
            'Scatter returns describe stock prices; position size is represented by bubble area. '
            'Ownership-aware dollar contributions are shown separately. Dividends and FX are excluded. '
            'Multi-session expected returns compound the model’s daily predictions; 30-session mode averages them. '
            'No multi-session residual z is shown because a daily z cannot be reused as a period significance score. '
            'Use US-listed USD tickers; foreign calendars and currencies need a separate comparison. '
            'During trading, quote delays can differ between stocks and the index.'
        )


def show_portfolio_history(as_of: str | None = None) -> None:
    snapshot = latest_snapshot()
    if not snapshot:
        return
    imported = snapshot.get('imported_at') or 'not recorded for this older import'
    st.caption(f"Holdings imported: {imported} · Statement dated {snapshot['as_of']} · Assumption: unchanged holdings.")
    st.caption('If you buy, sell or change quantities, reimport an updated report to refresh this view.')
    summary = portfolio_return_summary(snapshot)
    if summary.get('error'):
        return
    if as_of and as_of > snapshot['as_of'] and not latest_activity_statement():
        try:
            tickers = tuple(dict.fromkeys(row['symbol'] for row in snapshot['holdings']))
            extended = portfolio_history_with_estimates(snapshot, load_replay_prices(tickers, snapshot['as_of'], as_of))
            if extended.get('error'):
                raise ValueError(extended['error'])
            summary = extended
        except Exception as exc:
            st.warning(f'Could not extend the portfolio to {as_of}: {exc}. Showing reported history.')
    last = summary['daily'][-1]
    estimated = last.get('is_estimate', False)
    st.subheader(f"Your portfolio · through {last['date']}" + (' · estimated' if estimated else ' · reported'))
    stats = snapshot['key_statistics']
    a, b, c, d = st.columns(4)
    a.metric('Estimated value (USD)' if estimated else 'Reported NAV (USD)', f"{last.get('estimated_nav', float(stats['EndingNAV'])):,.2f}")
    b.metric('Return including estimates' if estimated else 'Reported TWR', f"{last['portfolio_cumulative_pct']:+.2f}%")
    c.metric('Historical portfolio beta', f"{summary['beta']:.2f}")
    d.metric('Correlation with S&P 500', f"{summary['correlation']:.2f}")
    st.caption(
        f"Source: imported IBKR daily TWR, {snapshot['period_start']} to {snapshot['as_of']} · "
        f"{summary['sample_size']} paired observations · SPXTR total-return benchmark. "
        'Historical beta includes changes in holdings during the report period.'
    )
    daily = pd.DataFrame(summary['daily'])
    drawdown = summary['gap_drawdown']
    a, b, c = st.columns(3)
    a.metric(f"Peak return gap · {drawdown['peak_date']}", f"{drawdown['peak_gap_pp']:+.2f} pp")
    b.metric(f"{'Estimated' if estimated else 'Latest'} return gap · {drawdown['end_date']}", f"{drawdown['latest_gap_pp']:+.2f} pp")
    c.metric('Gap change since peak', f"{drawdown['change_pp']:+.2f} pp")
    p_change, b_change = drawdown['portfolio_return_since_peak_pct'], drawdown['benchmark_return_since_peak_pct']
    if p_change is not None and b_change is not None:
        st.markdown(
            f"From **{drawdown['peak_date']}** to **{drawdown['end_date']}**, your portfolio "
            f"{'(including forward estimates) ' if estimated else ''}returned "
            f"**{p_change:+.2f}%** versus **{b_change:+.2f}%** for the S&P 500 total-return benchmark. "
            'This measures the cumulative return gap; regression alpha is a different measure.'
        )
    view = st.radio('Reported history view', ['Portfolio and index', 'Gap to index'], index=1, horizontal=True)
    daily['gap_pp'] = daily['portfolio_cumulative_pct'] - daily['benchmark_cumulative_pct']
    reported = daily.loc[~daily.get('is_estimate', pd.Series(False, index=daily.index)).fillna(False)]
    series = ['gap_pp'] if view == 'Gap to index' else ['portfolio_cumulative_pct', 'benchmark_cumulative_pct']
    figure = px.line(
        reported, x='date', y=series,
        labels={'value': 'Cumulative return (%)', 'date': 'Date', 'variable': 'Series'},
        title='Actual portfolio returns versus S&P 500 total return',
    )
    figure.for_each_trace(lambda trace: trace.update(name={'portfolio_cumulative_pct': 'Your portfolio', 'benchmark_cumulative_pct': 'S&P 500 total return'}.get(trace.name, trace.name)))
    if view == 'Gap to index':
        figure.update_layout(title='Actual reported return gap', yaxis_title='Portfolio minus index (percentage points)')
        figure.update_traces(name='Reported return gap')
        figure.add_vline(x=drawdown['peak_date'], line_dash='dot', line_color='#dc5058')
    if estimated:
        forward = daily.loc[daily['date'] >= snapshot['as_of']]
        for field in series:
            figure.add_trace(go.Scatter(
                x=forward['date'], y=forward[field], mode='lines', line={'dash': 'dot', 'width': 3},
                name={'gap_pp': 'Estimated gap', 'portfolio_cumulative_pct': 'Portfolio estimate',
                      'benchmark_cumulative_pct': 'Index price-return extension'}[field],
            ))
    figure.update_layout(title=f"Portfolio {'gap to' if view == 'Gap to index' else 'versus'} S&P 500 · through {last['date']}")
    st.plotly_chart(figure, width='stretch', theme=None, config={'displaylogo': False})
    if latest_activity_statement():
        st.caption('This historical curve uses the PortfolioAnalyst daily CSV. The latest Activity Statement return and forward price estimate appear in the current-portfolio section above.')
    else:
        st.info(
        f"Holdings source: {snapshot['as_of']}. Market view: {as_of or snapshot['as_of']}. "
        'Daily market prices update the same quantities without another import. Dotted points extend reported returns using price-only estimates; '
        'the index extension uses price returns after reported SPXTR total returns. Cash is constant; trades, dividends, fees, FX and accrual changes are excluded.'
        )
    if estimated and last['date'] == datetime.now(ZoneInfo('America/New_York')).date().isoformat():
        st.caption('Today’s market prices are provisional and may be delayed or incomplete.')
    show_gap_replay(snapshot, as_of)
    with st.expander('Imported positions and period trade totals'):
        st.dataframe(pd.DataFrame(snapshot['holdings']), hide_index=True, width='stretch')
        st.caption('Trade summary is aggregated across the report period. It contains no execution dates or individual fills.')
        st.dataframe(pd.DataFrame(snapshot['trade_summary']), hide_index=True, width='stretch')


def main() -> None:
    st.set_page_config(page_title='Market pulse | S&P 500', page_icon='📊', layout='wide', initial_sidebar_state='expanded')
    st.html('''<style>
        [data-testid="stSidebar"] + div:has(> [data-testid="stMain"]) {
            position: relative;
        }
        [data-testid="stMainBlockContainer"] { container-type: inline-size; }
        @container (max-width: 650px) {
            [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stMetric"]) {
                flex-wrap: wrap;
            }
            [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stMetric"])
                > [data-testid="stColumn"] {
                    min-width: 100% !important;
                    flex: 1 1 100% !important;
                }
        }
        .st-key-dated_contributor_charts, .st-key-replay_contributor_charts {
            container-type: inline-size;
        }
        @container (max-width: 1000px) {
            :is(.st-key-dated_contributor_charts, .st-key-replay_contributor_charts)
                [data-testid="stHorizontalBlock"] { flex-direction: column; }
            :is(.st-key-dated_contributor_charts, .st-key-replay_contributor_charts)
                [data-testid="stColumn"] {
                    width: 100% !important;
                    min-width: 100% !important;
                    flex: 1 1 auto !important;
                }
        }
    </style>''')
    st.title('Market pulse')
    st.markdown('**S&P 500 · How bad was the day?**')
    st.caption('Daily price returns, ranked against their own history. Lower percentile = worse day.')

    with st.sidebar:
        portfolio_view = None
        if latest_activity_statement():
            st.header('Portfolio')
            portfolio_view = st.radio('Portfolio view', PORTFOLIO_VIEWS, key='portfolio_view', label_visibility='collapsed')
            st.divider()
        st.header('S&P 500 daily gauge')
        today = datetime.now(ZoneInfo('America/New_York')).date()
        as_of = st.date_input('Through session', value=today, max_value=today)
        sessions = st.slider('Trading sessions', min_value=1, max_value=31, value=7)
        years = st.selectbox('Historical baseline (years)', [1, 3, 5, 10, 20], index=3)
        if st.button('Refresh prices', width='stretch'):
            load_gauge.clear()
            load_comparison.clear()
            load_replay_prices.clear()
        st.caption('Yahoo Finance · ^GSPC price index · Cache: 5 minutes')
        st.caption('Seven sessions means seven trading days, including the latest available daily bar.')

    show_activity_portfolio(as_of.isoformat(), portfolio_view)
    with st.expander('Portfolio TWR and S&P 500 · reported history', expanded=False):
        show_portfolio_history(as_of.isoformat())

    try:
        with st.spinner('Loading daily prices and historical returns…'):
            report = load_gauge(sessions, years, as_of.isoformat())
    except Exception as exc:
        st.error(f'Could not load the S&P 500 gauge. {exc}')
        st.info('Check your connection and use Refresh prices to retry.')
        return

    for warning in report['warnings']:
        st.warning(warning)
    day = report['days'][-1]
    st.subheader(f"Latest available session · {day['date']}")
    first, second, third = st.columns(3)
    first.metric('Daily price return', f"{day['return_pct']:+.2f}%")
    second.metric('Historical percentile', f"{day['percentile']:.2f}%")
    third.metric('Earlier sessions compared', f"{day['sample_size']:,}")
    st.markdown(
        f"**{day['percentile']:.2f}% of earlier days had an equal or worse return** "
        f"({day['equal_or_worse_count']:,} of {day['sample_size']:,} sessions)."
    )
    if day['status'] == 'provisional':
        st.info(
            "The latest bar is dated today in New York and is marked provisional, including after the close. "
            'Quotes may be delayed or revised. During trading, this is a partial-day move compared with full-day history.'
        )
    st.caption(
        f"Retrieved {report['fetched_at']} · Baseline {day['baseline_start']} to {day['baseline_end']} · "
        'Retrieval time is not the quote timestamp.'
    )

    gauge_column, returns_column = st.columns([1, 1.6])
    config = {'displaylogo': False, 'toImageButtonOptions': {'format': 'png', 'scale': 2}}
    with gauge_column:
        st.plotly_chart(market_gauge_figure(report), width='stretch', theme=None, config=config)
    with returns_column:
        st.plotly_chart(market_returns_figure(report), width='stretch', theme=None, config=config)
    st.plotly_chart(market_distribution_figure(report), width='stretch', theme=None, config=config)

    show_stock_comparison(day['date'])

    with st.expander('Session returns and ranks'):
        table = pd.DataFrame(report['days'])[
            ['date', 'close', 'return_pct', 'percentile', 'sample_size', 'status']
        ].rename(columns={
            'date': 'Session', 'close': 'Index close', 'return_pct': 'Return (%)',
            'percentile': 'Percentile (%)', 'sample_size': 'Baseline sessions', 'status': 'Status',
        })
        st.dataframe(table, hide_index=True, width='stretch')
        st.download_button('Download session data', table.to_csv(index=False), 'sp500-daily-gauge.csv', 'text/csv')

    with st.expander('Export a chart'):
        st.caption('Interactive HTML works offline. PNG uses Kaleido with local Chrome or Chromium.')
        st.download_button(
            'Download interactive snapshot', market_snapshot_figure(report).to_html(include_plotlyjs=True),
            f"sp500-{day['date']}.html", 'text/html',
        )
        if st.button('Prepare PNG snapshot'):
            try:
                snapshot = render_market_snapshot_png(report)
            except Exception:
                st.error('PNG export needs Chrome/Chromium on this machine. Install Chrome, or use the camera icon on a chart.')
            else:
                st.download_button('Download PNG snapshot', snapshot, f"sp500-{day['date']}.png", 'image/png')

    with st.expander('How the gauge works'):
        st.markdown(
            'A return is `(close / previous session close − 1) × 100`. The percentile is '
            '`100 × count(earlier daily returns ≤ this return) / count(earlier daily returns)`. '
            'Each day uses the selected number of calendar years before that day; the scored day and future '
            'days are excluded. A 5% reading means a bottom-5% day in that sample. '
            'The distribution below the gauges belongs to the latest displayed session.\n\n'
            'These are empirical frequencies, not forecasts. No bell curve is assumed. The index measures '
            'price performance, excluding dividends; the gauge does not measure how many stocks fell. '
            'Today’s daily bar is provisional until the next New York date. Historical bars may also be revised.'
        )
        st.link_button('Source: Yahoo Finance daily prices', report['source_url'])


if __name__ == '__main__':
    main()
