"""Check Telegram routing and delivery without using credentials or the network."""

import os
import unittest
from unittest.mock import patch

import requests

from stocks_agent import telegram


class TelegramTest(unittest.IsolatedAsyncioTestCase):
    async def test_poll_replies_only_to_the_configured_private_chat(self):
        def update(number, chat_id, chat_type, text):
            return {
                "update_id": number,
                "message": {"chat": {"id": chat_id, "type": chat_type}, "text": text},
            }

        updates = [
            update(1, 999, "private", "/portfolio"),
            update(2, 123, "group", "/portfolio"),
            update(3, 123, "private", "/help@different_bot"),
            update(4, 123, "private", "/fundamentals NVDA"),
        ]
        updates[0]["message"]["document"] = {"file_id": "unauthorized"}
        with (
            patch.object(telegram, "telegram_request", side_effect=[
                {"result": {"username": "stocks_bot"}},
                {"result": updates},
                telegram.TelegramAPIError("getUpdates", 409),
            ]) as request,
            patch.object(telegram.tools, "get_company_info_basic", return_value={"ticker": "NVDA"}) as info,
            patch.object(telegram, "send_telegram_message") as send,
        ):
            with self.assertRaises(telegram.TelegramAPIError):
                await telegram.StockTelegramBot().poll("fake-token", "123")
        info.assert_called_once_with("NVDA")
        send.assert_called_once()
        self.assertIn('"ticker": "NVDA"', send.call_args.args[0])
        self.assertEqual(send.call_args.args[2], "123")
        self.assertEqual(request.call_args.args[2]["offset"], 5)

    async def test_direct_tool_accepts_json_and_rejects_nonregistered_functions(self):
        bot = telegram.StockTelegramBot()
        mock_tool = telegram.AVAILABLE_TOOLS["get_eps_trend"]
        with patch.dict(telegram.AVAILABLE_TOOLS, {"get_eps_trend": lambda ticker: {"ticker": ticker}}):
            self.assertIn('"ticker": "NVDA"', await bot.reply('/tool get_eps_trend {"ticker":"NVDA"}'))
            self.assertIn("Invalid tool arguments", await bot.reply('/tool get_eps_trend {"unexpected":1}'))
        self.assertIs(telegram.AVAILABLE_TOOLS["get_eps_trend"], mock_tool)
        self.assertIn("Usage", await bot.reply("/tool send_telegram_message {}"))

    def test_send_splits_replies_and_removes_credentials(self):
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "private-openai-key"}),
            patch.object(telegram, "telegram_request", return_value={"ok": True}) as request,
        ):
            telegram.send_telegram_message("private-openai-key\n" + "🚀" * 4200, "fake-token", "123")
        self.assertEqual(request.call_count, 3)
        sent = [call.args[2]["text"] for call in request.call_args_list]
        self.assertTrue(all(len(chunk.encode("utf-16-le")) // 2 <= 4096 for chunk in sent))
        self.assertNotIn("private-openai-key", "".join(sent))
        self.assertEqual("".join(sent).count("🚀"), 4200)

    def test_transport_failure_does_not_expose_token(self):
        with patch.object(telegram.requests, "post", side_effect=requests.Timeout("fake-token")):
            with self.assertRaises(telegram.TelegramAPIError) as failure:
                telegram.telegram_request("fake-token", "getUpdates", {})
        self.assertNotIn("fake-token", str(failure.exception))
