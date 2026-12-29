"""Stock Analysis Agents."""

from .simple_agent import SimpleAgent
from .conversation_agent import ConversationAgent
from .structured_agent import StructuredAgent
from .free_agent import FreeAgent

# Also expose for direct use
from .tools import (
    get_company_info_basic,
    get_company_info,
    get_eps_trend,
    get_earnings_dates,
    get_earnings_analysis,
    get_historical_prices,
    get_market_daily_gauge,
    get_stock_market_comparison,
    get_daily_close_series,
    get_ticker_news,
    search_news_by_ticker,
    search_news_by_query,
    search_companies,
    get_top_value_companies,
    get_top_growth_companies,
    get_polymarket_stock_markets,
    # NEW: Enhanced social sentiment tools
    get_twitter_posts_by_engagement,
    get_reddit_discussions_by_impact,
    get_social_sentiment,
    get_assetfeed_sentiment,
    # NEW: SEC filing analysis
    get_sec_filing
)

__all__ = [
    'SimpleAgent',
    'ConversationAgent',
    'StructuredAgent',
    'FreeAgent',
    # Tools
    'get_company_info_basic',
    'get_company_info',
    'get_eps_trend',
    'get_earnings_dates',
    'get_earnings_analysis',
    'get_historical_prices',
    'get_market_daily_gauge',
    'get_stock_market_comparison',
    'get_daily_close_series',
    'get_ticker_news',
    'search_news_by_ticker',
    'search_news_by_query',
    'search_companies',
    'get_top_value_companies',
    'get_top_growth_companies',
    'get_twitter_posts_by_engagement',
    'get_reddit_discussions_by_impact',
    'get_social_sentiment',
    'get_assetfeed_sentiment',
    'get_polymarket_stock_markets',
    'get_sec_filing'
]
