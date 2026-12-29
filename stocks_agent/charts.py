"""Reusable Plotly market charts for dashboards and future message attachments.

Install the dashboard extra to use this module. It has no Streamlit or Telegram
dependency; callers pass a report from tools.get_market_daily_gauge.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from .portfolio import partition_replay_contributors

RED = '#dc5058'
GREEN = '#26987d'
BLUE = '#5787df'
INK = '#243247'


def _style(figure: go.Figure, height: int = 340) -> go.Figure:
    figure.update_layout(
        template='plotly_white', height=height,
        font={'family': 'Arial, sans-serif', 'size': 14, 'color': INK},
        margin={'l': 35, 'r': 25, 't': 65, 'b': 45},
        paper_bgcolor='white', plot_bgcolor='white', showlegend=False,
        title_font={'color': INK}, legend_font={'color': INK},
    )
    figure.update_xaxes(color=INK, tickfont={'color': INK, 'size': 14}, gridcolor='#e5eaf0')
    figure.update_yaxes(color=INK, tickfont={'color': INK, 'size': 14}, gridcolor='#e5eaf0')
    return figure


def current_positions_figure(analysis: dict, cut: str = 'symbol') -> go.Figure:
    """Reported-cost unrealised dollars, aggregated without averaging stock returns."""
    table = pd.DataFrame(analysis['positions'])
    grouped = table.groupby(cut, dropna=False)[['unrealized_pnl', 'value', 'cost_basis']].sum().reset_index()
    grouped = grouped.sort_values('unrealized_pnl')
    grouped['direction'] = grouped['unrealized_pnl'].map(lambda value: 'Gain' if value >= 0 else 'Loss')
    figure = px.bar(grouped, x='unrealized_pnl', y=cut, orientation='h', color='direction',
                    color_discrete_map={'Gain': GREEN, 'Loss': RED}, text='unrealized_pnl',
                    hover_data=['value', 'cost_basis'],
                    labels={'unrealized_pnl': 'Unrealised P&L (USD)', cut: '', 'value': 'Market value', 'cost_basis': 'Cost basis'},
                    title=f"Current holdings · unrealised P&L · {analysis['as_of']}")
    figure.update_traces(texttemplate='$%{x:,.0f}', textposition='outside', cliponaxis=False)
    _style(figure, max(380, len(grouped) * 27 + 150))
    figure.update_layout(margin={'l': 25, 'r': 100, 't': 70, 'b': 50})
    figure.update_xaxes(tickprefix='$', zeroline=True, zerolinecolor=INK)
    return figure


def activity_nav_figure(statement: dict) -> go.Figure:
    """Broker NAV bridge; lending is already included in Interest."""
    flows = statement['cashflow']
    labels = list(flows)
    figure = go.Figure(go.Waterfall(
        x=labels, y=[float(flows[label]) for label in labels],
        measure=['absolute' if label == 'Starting Value' else 'total' if label == 'Ending Value' else 'relative' for label in labels],
        connector={'line': {'color': '#a8b4c4'}}, increasing={'marker': {'color': GREEN}},
        decreasing={'marker': {'color': RED}}, totals={'marker': {'color': INK}},
    ))
    _style(figure, 540)
    figure.update_layout(title=f"IBKR NAV reconciliation · {statement['period_start']} to {statement['as_of']}", margin={'b': 160})
    figure.update_yaxes(title='USD', tickprefix='$')
    return figure


def market_gauge_figure(report: dict) -> go.Figure:
    """Latest session's empirical percentile; lower means a worse return."""
    day = report['days'][-1]
    figure = go.Figure(go.Indicator(
        mode='gauge+number', value=day['percentile'],
        number={'suffix': '%', 'valueformat': '.1f', 'font': {'size': 48}},
        title={'text': f"{report['ticker']} · {day['date']}<br>Historical percentile"},
        gauge={
            'axis': {'range': [0, 100], 'tickvals': [0, 5, 25, 50, 75, 95, 100]},
            'bar': {'color': INK, 'thickness': 0.22},
            'borderwidth': 0,
            'steps': [
                {'range': [0, 5], 'color': RED},
                {'range': [5, 25], 'color': '#eda6a2'},
                {'range': [25, 75], 'color': '#e5eaf0'},
                {'range': [75, 95], 'color': '#a3d7c6'},
                {'range': [95, 100], 'color': GREEN},
            ],
            'threshold': {'value': day['percentile'], 'line': {'color': INK, 'width': 4}},
        },
    ))
    figure.add_annotation(
        x=0.5, y=-0.15, xref='paper', yref='paper', showarrow=False,
        text=f"Daily return {day['return_pct']:+.2f}% · {day['status']}<br>0 = worst · 100 = best",
    )
    return _style(figure, 360)


def market_returns_figure(report: dict) -> go.Figure:
    """Plotly Express bars with daily returns and historical rank on hover."""
    days = pd.DataFrame(report['days'])
    days['direction'] = days['return_pct'].map(lambda value: 'Down' if value < 0 else 'Up')
    days['return_label'] = days['return_pct'].map(lambda value: f'{value:+.2f}%')
    figure = px.bar(
        days, x='date', y='return_pct', color='direction', text='return_label',
        color_discrete_map={'Down': RED, 'Up': GREEN},
        hover_data={'percentile': ':.2f', 'sample_size': True, 'status': True, 'direction': False},
        labels={'return_pct': 'Daily return (%)', 'date': 'Session', 'percentile': 'Percentile (%)'},
        title=f"{report['ticker']} · Last {len(days)} trading sessions",
    )
    figure.update_traces(texttemplate='%{text}', textposition='outside', cliponaxis=False)
    figure.update_xaxes(type='category', title=None)
    figure.update_yaxes(ticksuffix='%', zerolinecolor='#afbac7')
    return _style(figure)


def market_distribution_figure(report: dict) -> go.Figure:
    """Empirical distribution for the latest session, without a normal fit."""
    day = report['days'][-1]
    figure = px.histogram(
        pd.DataFrame(report['distribution']), x='return_pct', nbins=100,
        histnorm='probability', color_discrete_sequence=[BLUE],
        labels={'return_pct': 'Daily return (%)'}, title='How unusual was this session?',
    )
    figure.add_vline(
        x=day['return_pct'], line_color=RED if day['return_pct'] < 0 else GREEN,
        line_width=3, annotation_text=f"{day['date']}: {day['return_pct']:+.2f}%",
        annotation_position='top right',
    )
    figure.update_layout(bargap=0.05)
    figure.update_xaxes(ticksuffix='%')
    figure.update_yaxes(title='Share of historical sessions', tickformat='.0%')
    return _style(figure, 370)


def market_snapshot_figure(report: dict) -> go.Figure:
    """A self-contained gauge and recent return chart suitable for an attachment."""
    day = report['days'][-1]
    figure = make_subplots(
        rows=1, cols=2, specs=[[{'type': 'indicator'}, {'type': 'xy'}]],
        column_widths=[0.4, 0.6], horizontal_spacing=0.1,
    )
    gauge = market_gauge_figure(report).data[0]
    gauge.title.text = 'Historical percentile'
    figure.add_trace(gauge, row=1, col=1)
    for trace in market_returns_figure(report).data:
        figure.add_trace(trace, row=1, col=2)
    figure.update_xaxes(type='category', title=None, row=1, col=2)
    figure.update_yaxes(ticksuffix='%', title='Daily return', row=1, col=2)
    _style(figure, 460)
    figure.update_layout(
        title=f"{report['ticker']} · {day['date']} · {day['return_pct']:+.2f}% · {day['status']}",
        margin={'l': 45, 'r': 35, 't': 100, 'b': 100},
        annotations=[{
            'x': 0, 'y': -0.25, 'xref': 'paper', 'yref': 'paper', 'showarrow': False,
            'xanchor': 'left', 'align': 'left', 'font': {'size': 13},
            'text': (
                f"{day['equal_or_worse_count']:,} / {day['sample_size']:,} earlier sessions had an equal or worse return. "
                f"Baseline: {day['baseline_start']} to {day['baseline_end']}.<br>"
                f"Source: Yahoo Finance · Retrieved {report['fetched_at']} · Price returns, excluding dividends. "
                'Historical frequency, not a forecast.'
            ),
        }],
    )
    return figure


def render_market_snapshot_png(report: dict) -> bytes:
    """Render reusable PNG bytes through Kaleido (requires local Chrome/Chromium)."""
    return market_snapshot_figure(report).to_image(format='png', width=1400, height=460, scale=2)


def stock_comparison_figure(report: dict) -> go.Figure:
    """Actual versus beta-expected returns; points above the line did better."""
    window = report.get('window_sessions', 1)
    average = report.get('aggregation') == 'average_daily'
    measure = 'Average daily' if average else 'Daily' if window == 1 else 'Cumulative'
    weighted = all('weight_pct' in row for row in report['stocks'])
    hover = {'beta': ':.2f', 'vs_index_pp': ':+.2f', 'sample_size': True}
    if window == 1:
        hover['residual_z'] = ':.2f'
    figure = px.scatter(
        pd.DataFrame(report['stocks']), x='expected_return_pct', y='return_pct', text='ticker',
        color='vs_beta_pp', color_continuous_scale=[RED, '#eef1f5', GREEN], color_continuous_midpoint=0,
        hover_name='ticker', hover_data=hover,
        size='weight_pct' if weighted else None, size_max=34,
        labels={
            'expected_return_pct': f'{measure} return expected by model (%)',
            'return_pct': f'Actual {measure.lower()} return (%)', 'vs_beta_pp': 'Ahead of model (pp)',
            'vs_index_pp': 'Ahead of index (pp)', 'residual_z': 'Residual z',
            'weight_pct': 'Current share of gross holdings (%)',
        },
        title=f"{measure} returns · {window} session{'s' if window != 1 else ''}<br><sup>{report.get('period_start', report['date'])} to {report['date']}<br>Above line = better than beta expected</sup>",
    )
    low = min(min(row['return_pct'], row['expected_return_pct']) for row in report['stocks']) - 0.5
    high = max(max(row['return_pct'], row['expected_return_pct']) for row in report['stocks']) + 0.5
    figure.add_shape(type='line', x0=low, y0=low, x1=high, y1=high, line={'color': '#9aa7b8', 'dash': 'dash'})
    marker = {'line': {'width': 1, 'color': 'white'}}
    marker.update({'sizemin': 5} if weighted else {'size': 14})
    figure.update_traces(marker=marker, textposition='top center')
    _style(figure, 460)
    figure.update_layout(coloraxis_colorbar={'title': 'vs beta (pp)'})
    return figure


def period_contribution_figure(contributions: dict, field: str = 'vs_index_pnl') -> go.Figure:
    """Additive dollar contribution of covered remaining positions."""
    table = pd.DataFrame(contributions['positions']).sort_values(field)
    table['sign'] = table[field].map(lambda value: 'Positive' if value >= 0 else 'Negative')
    average = contributions['aggregation'] == 'average_daily'
    benchmark = 'S&P 500' if field == 'vs_index_pnl' else 'beta model'
    figure = px.bar(table, x=field, y='ticker', color='sign', orientation='h', text=field,
        color_discrete_map={'Positive': GREEN, 'Negative': RED},
        hover_data=['weight_pct', 'pnl', 'exposure_proof'],
        labels={field: ('Average daily' if average else 'Cumulative') + f' excess price P&L vs {benchmark} (USD)',
                'ticker': '', 'weight_pct': 'Current gross weight (%)', 'pnl': 'Price P&L (USD)'},
        title=f"Covered holdings · contribution vs {benchmark}<br><sup>{contributions['period_start']} to {contributions['date']}</sup>")
    figure.update_traces(texttemplate='$%{x:,.0f}', textposition='outside', cliponaxis=False)
    _style(figure, max(400, len(table) * 27 + 150))
    figure.update_layout(margin={'l': 25, 'r': 100, 't': 85, 'b': 55})
    figure.update_xaxes(tickprefix='$', zeroline=True, zerolinecolor=INK)
    return figure


def portfolio_gap_figure(
    replay: dict, top_n: int = 8, units: str = 'USD',
    basis: str = 'Relative to S&P 500', cohort: str = 'All', include_remainder: bool = True,
) -> go.Figure:
    """Stack selected end-period winners/losers; each cohort retains its own remainder."""
    daily = replay['daily']
    field = 'components' if basis == 'Relative to S&P 500' else 'absolute_components'
    ranked = sorted(daily[-1][field], key=lambda s: abs(daily[-1][field][s]), reverse=True)
    if cohort == 'Positive':
        ranked = [s for s in ranked if daily[-1][field][s] > 1e-8]
    elif cohort == 'Negative':
        ranked = [s for s in ranked if daily[-1][field][s] < -1e-8]
    elif cohort == 'Neutral':
        ranked = partition_replay_contributors(replay, top_n, basis)['Neutral']
    if cohort == 'Neutral':
        selected, remainder = ranked, []
    else:
        selected = ranked[:top_n]
        remainder = ranked[top_n:] if include_remainder else []
        if not include_remainder:
            ranked = selected
    groups = {s: [row[field][s] for row in daily] for s in selected}
    if remainder:
        groups['Other holdings'] = [sum(row[field][s] for s in remainder) for row in daily]
    scale = 100 / replay['starting_capital'] if units == 'Percentage points' else 1
    colors = px.colors.qualitative.Alphabet if cohort == 'Neutral' else px.colors.qualitative.Safe
    figure = go.Figure()
    dates = [row['date'] for row in daily]
    for i, (symbol, values) in enumerate(groups.items()):
        for sign in (1, -1):
            figure.add_trace(go.Scatter(
                x=dates, y=[max(v * scale, 0) if sign == 1 else min(v * scale, 0) for v in values],
                customdata=[v * scale for v in values], name=symbol, legendgroup=symbol,
                showlegend=sign == 1, stackgroup='positive' if sign == 1 else 'negative',
                line={'width': 0.6, 'color': colors[i % len(colors)]},
                hovertemplate='%{x}<br>' + symbol + ': %{customdata:,.2f}<extra></extra>',
            ))
            if sign == -1:
                figure.data[-1].update(hovertemplate=None, hoverinfo='skip')
    total_label = ('Net gap' if field == 'components' else 'Net growth') + (' (all holdings)' if cohort == 'All' else f' ({cohort.lower()} group)')
    figure.add_trace(go.Scatter(x=dates, y=[sum(r[field][s] for s in ranked) * scale for r in daily], name=total_label,
                               mode='lines', line={'color': INK, 'width': 3}))
    height = max(640, 90 + 125 + (len(groups) + 1) * 24) if cohort == 'Neutral' else 640
    _style(figure, height)
    figure.update_layout(
        title=f"{cohort} contributors · {'vs S&P 500' if field == 'components' else 'absolute growth'}<br><sup>{dates[0]} to {dates[-1]}</sup>", showlegend=True,
        hovermode='x unified', legend={'orientation': 'h', 'y': -0.3},
        margin={'l': 65, 'r': 155, 't': 90, 'b': 125},
        yaxis={'title': ('Relative contribution' if field == 'components' else 'Growth contribution') + (' (pp)' if units == 'Percentage points' else ' (USD)'),
               'tickprefix': '' if units == 'Percentage points' else '$', 'zerolinecolor': '#74849b'},
        xaxis={'range': [dates[0], dates[-1]],
               'rangeslider': {'visible': True, 'thickness': 0.08, 'range': [dates[0], dates[-1]]}},
    )
    # Label the centre of each stacked band at its final date. Leader lines
    # spread labels vertically when small bands would otherwise overlap.
    if groups:
        positive = [sum(max(values[i] * scale, 0) for values in groups.values()) for i in range(len(dates))]
        negative = [sum(min(values[i] * scale, 0) for values in groups.values()) for i in range(len(dates))]
        low, high = min(negative), max(positive)
        padding = max((high - low) * .07, 1e-6)
        low, high = low - padding, high + padding
        figure.update_yaxes(range=[low, high])
        plot_height = height - 90 - 125
        labels, above, below = [], 0.0, 0.0
        for i, (symbol, values) in enumerate(groups.items()):
            value = values[-1] * scale
            centre = (above if value >= 0 else below) + value / 2
            if value >= 0:
                above += value
            else:
                below += value
            if abs(value) > 1e-10 or cohort == 'Neutral':
                pixel = (high - centre) / (high - low) * plot_height
                labels.append({'symbol': symbol, 'centre': centre, 'pixel': pixel,
                               'color': colors[i % len(colors)]})
        labels.sort(key=lambda label: label['pixel'])
        placed = []
        for label in labels:
            placed.append(max(label['pixel'], placed[-1] + 24 if placed else 12))
        if placed and placed[-1] > plot_height - 12:
            placed[-1] = plot_height - 12
            for i in range(len(placed) - 2, -1, -1):
                placed[i] = min(placed[i], placed[i + 1] - 24)
        for label, pixel in zip(labels, placed):
            figure.add_annotation(
                x=dates[-1], y=label['centre'], xref='x', yref='y',
                text=label['symbol'], showarrow=True, ax=20, ay=pixel - label['pixel'],
                axref='pixel', ayref='pixel', xanchor='left',
                arrowhead=0, arrowwidth=1.3, arrowcolor=label['color'],
                bgcolor='rgba(255,255,255,0.96)', bordercolor=label['color'],
                borderwidth=1, borderpad=3, font={'color': INK, 'size': 15},
            )
    if not ranked:
        figure.add_annotation(text=f'No {cohort.lower()} contributors at the end of this period.', x=.5, y=.5, xref='paper', yref='paper', showarrow=False)
    return figure
