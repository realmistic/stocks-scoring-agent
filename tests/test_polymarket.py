"""Regression checks for discovery and probability history using public API payloads."""

import json
import unittest
from unittest.mock import Mock, patch

import requests
from ollama import ChatResponse

from stocks_agent import FreeAgent, get_polymarket_stock_markets


def response(payload):
    return Mock(**{"json.return_value": payload})


def search_page(events=None, has_more=False):
    return response({"events": events, "pagination": {"hasMore": has_more}})


class PolymarketTest(unittest.IsolatedAsyncioTestCase):
    @patch("stocks_agent.free_agent.chat")
    @patch("stocks_agent.tools.requests.Session")
    async def test_agent_returns_ranked_open_questions_with_outcome_history(self, session, chat):
        api = session.return_value.__enter__.return_value
        lower = {
            "id": "1", "question": "Will Nvidia hit $200?", "active": True,
            "acceptingOrders": True, "volume24hr": 5, "volumeNum": 600,
        }
        top = {
            **lower,
            "id": "2", "question": "Will Nvidia report $50B in revenue?", "slug": "revenue",
            "volume24hr": "20", "volumeNum": 0, "volume": "99",
            "outcomes": '["No", "Yes"]', "outcomePrices": '["0.15", "0.85"]',
            "version": "v2", "positionIds": ["no-id", "yes-id"], "clobTokenIds": '["legacy"]',
        }
        unrelated = {**top, "id": "3", "question": "Will Microsoft win?", "volume24hr": 500}
        closed = {**top, "id": "4", "closed": True, "volume24hr": 1000}
        event = {"title": "Company earnings", "slug": "earnings"}
        api.get.side_effect = [
            search_page([{**event, "markets": [lower, closed, unrelated]}], has_more=True),
            search_page([{**event, "markets": [top]}]),
            search_page([{**event, "markets": [top]}]),
        ]
        api.post.return_value = response({
            "history": {"yes-id": [{"t": 172800, "p": 0.8}, {"t": 86400, "p": 0.6}]},
        })

        tool_name = "get_polymarket_stock_markets"
        chat.side_effect = [
            ChatResponse(message={
                "role": "assistant",
                "tool_calls": [{"function": {"name": tool_name, "arguments": {
                    "ticker": "NVDA", "company_name": "Nvidia", "limit": 1, "history_interval": "1w",
                }}}],
            }),
            ChatResponse(message={"role": "assistant", "content": "Market report received."}),
        ]

        agent = FreeAgent()
        definition = next(tool["function"] for tool in agent.tools if tool["function"]["name"] == tool_name)
        self.assertIn("ticker", definition["parameters"]["properties"])
        result = await agent.ask("Show the top open Polymarket question for Nvidia.", False, False)
        self.assertEqual(result, "Market report received.")
        message = chat.call_args.kwargs["messages"][-1]
        self.assertEqual(message["tool_name"], tool_name)
        report = json.loads(message["content"])
        self.assertEqual(report["markets_found"], 2)
        self.assertEqual(report["search_pages_fetched"], 3)
        self.assertEqual(len(report["markets"]), 1)
        market = report["markets"][0]
        self.assertEqual(market["url"], "https://polymarket.com/event/earnings/revenue")
        self.assertEqual(market["volume_24h_usd"], 20)
        self.assertEqual(market["volume_total_usd"], 0)
        no, yes = market["outcomes"]
        self.assertIsNone(no["history_change_pp"])
        self.assertIsNone(no["history_elapsed_seconds"])
        self.assertEqual(yes["probability_pct"], 85)
        self.assertEqual(yes["history_change_pp"], 20)
        self.assertEqual(yes["history_elapsed_seconds"], 86400)
        self.assertEqual([point["probability_pct"] for point in yes["history"]], [60, 80])
        self.assertEqual(api.post.call_args.kwargs["json"]["markets"], ["no-id", "yes-id"])

    @patch("stocks_agent.tools.requests.Session")
    def test_search_failure_and_empty_results_are_distinct(self, session):
        api = session.return_value.__enter__.return_value
        api.get.side_effect = requests.Timeout
        failed = get_polymarket_stock_markets("BABA", "Alibaba")
        self.assertIn("error", failed)
        self.assertEqual(failed["search_pages_fetched"], 0)

        api.get.side_effect = None
        api.get.return_value = search_page()
        empty = get_polymarket_stock_markets("BABA", "Alibaba")
        self.assertNotIn("error", empty)
        self.assertEqual(empty["markets"], [])
        api.post.assert_not_called()
