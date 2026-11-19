"""Telegram transport and stock command routing with a local preview."""

import argparse
import asyncio
import inspect
import json
import logging
import os
import re

import requests
from agents import set_tracing_disabled

from . import tools
from .conversation_agent import ConversationAgent
from .free_agent import FreeAgent
from .polymarket_report import format_report
from .portfolio import MAX_PDF_BYTES, format_portfolio, import_ibkr_pdf
from .portfolio_alert import load_configured_portfolio, run_portfolio_check
from .simple_agent import SimpleAgent
from .structured_agent import StructuredAgent

DIRECT_COMMANDS = {
    "/fundamentals": "get_company_info_basic",
    "/earnings": "get_earnings_analysis",
    "/news": "get_ticker_news",
}
AVAILABLE_TOOLS = {tool.name: getattr(tools, tool.name) for tool in tools.AGENT_TOOLS}
AVAILABLE_TOOLS[tools.get_company_info_basic.__name__] = tools.get_company_info_basic
HELP = """Stock analysis
/fundamentals NVDA · company metrics
/earnings NVDA · earnings, estimates and revisions
/news NVDA · recent headlines
/polymarket NVDA · prediction markets and history
/portfolio · portfolio alert preview
/holdings · holdings from the latest IBKR PDF
/pnl · reported gains and losses by symbol
/tools · available functions and arguments
/tool get_eps_trend {"ticker":"NVDA"} · call a function directly
/ask Compare NVDA and AMD · SimpleAgent
/chat What about earnings? · ConversationAgent with follow-ups
/analyze NVDA · StructuredAgent
/local Compare NVDA and AMD · FreeAgent via Ollama
/reset · clear conversation history
Send an IBKR PortfolioAnalyst PDF as a document to update your saved portfolio.
Send a plain question to use the SimpleAgent."""

logger = logging.getLogger(__name__)


class TelegramAPIError(RuntimeError):
    def __init__(self, method: str, code: int | None = None, retry_after: int | None = None):
        status = f" (HTTP {code})" if code is not None else ""
        super().__init__(f"Telegram {method} failed{status}.")
        self.code = code
        self.retry_after = retry_after


def telegram_request(token: str, method: str, payload: dict, timeout: int = 10) -> dict:
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{token}/{method}", json=payload, timeout=timeout
        )
    except requests.RequestException:
        # Request exceptions can contain the token in the URL.
        raise TelegramAPIError(method) from None
    try:
        data = response.json()
    except ValueError:
        raise TelegramAPIError(method, response.status_code) from None
    if not isinstance(data, dict):
        raise TelegramAPIError(method, response.status_code)
    if not response.ok or not data.get("ok"):
        raise TelegramAPIError(
            method, data.get("error_code", response.status_code),
            (data.get("parameters") or {}).get("retry_after"),
        )
    return data


def redact_provider_keys(text: str) -> str:
    for name in ("TELEGRAM_BOT_TOKEN", "OPENAI_API_KEY", "POLYGON_API_KEY", "XAI_API_KEY"):
        value = os.getenv(name)
        if value:
            text = text.replace(value, "[redacted]")
    return text


def send_telegram_message(
    text: str, bot_token: str | None = None, chat_id: str | None = None, timeout: int = 10
) -> dict:
    """Send plain text to the configured chat, splitting long replies."""
    token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN")
    target = chat_id or os.getenv("TELEGRAM_CHAT_ID")
    if not token or not target:
        raise ValueError("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.")

    remaining = redact_provider_keys(text).replace(token, "[redacted]").strip()
    if not remaining:
        raise ValueError("Telegram message is empty.")
    # 2,000 Unicode code points fit even when every character occupies two UTF-16 units.
    limit = 2000
    while remaining:
        split = len(remaining)
        if split > limit:
            split = remaining.rfind("\n", 0, limit + 1)
            if split < limit // 2:
                split = limit
        chunk, remaining = remaining[:split], remaining[split:].lstrip("\n")
        result = telegram_request(
            token, "sendMessage",
            {"chat_id": target, "text": chunk, "link_preview_options": {"is_disabled": True}},
            timeout,
        )
    return result


def _download_pdf(token: str, document: dict) -> bytes:
    if (
        not document.get("file_id")
        or document.get("file_size", 0) > MAX_PDF_BYTES
        or not document.get("file_name", "").lower().endswith(".pdf")
    ):
        raise ValueError("Send an IBKR PortfolioAnalyst PDF of 20 MB or less.")
    file = telegram_request(token, "getFile", {"file_id": document["file_id"]})["result"]
    path = file.get("file_path", "")
    if not re.fullmatch(r"(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_.-]+", path):
        raise TelegramAPIError("file download")
    try:
        with requests.get(
            f"https://api.telegram.org/file/bot{token}/{path}", stream=True, timeout=20
        ) as response:
            response.raise_for_status()
            data = bytearray()
            for chunk in response.iter_content(chunk_size=65536):
                data.extend(chunk)
                if len(data) > MAX_PDF_BYTES:
                    raise ValueError("Send an IBKR PortfolioAnalyst PDF of 20 MB or less.")
    except requests.RequestException:
        raise TelegramAPIError("file download") from None
    return bytes(data)


def _format_result(result: dict) -> str:
    if result.get("error"):
        return str(result["error"])
    output = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    if len(output) > 6000:
        return output[:6000] + "\n… Output shortened. Use the Python tool for the full result."
    return output


def _tool_call(arguments: str):
    name, _, raw = arguments.strip().partition(" ")
    if name not in AVAILABLE_TOOLS:
        return "Usage: /tool FUNCTION {JSON arguments}. Run /tools to see the available functions."
    function = AVAILABLE_TOOLS[name]
    try:
        kwargs = json.loads(raw) if raw.strip() else {}
        if not isinstance(kwargs, dict):
            return "Tool arguments must be a JSON object."
        inspect.signature(function).bind(**kwargs)
    except (ValueError, TypeError) as exc:
        return f"Invalid tool arguments: {exc}"
    return function, kwargs


class StockTelegramBot:
    def __init__(self, portfolio_path: str | None = None):
        self.portfolio_path = portfolio_path
        self.conversation: ConversationAgent | None = None

    async def reply(self, text: str) -> str:
        text = redact_provider_keys(text).strip()
        parts = text.split(maxsplit=1)
        command = parts[0].split("@", 1)[0].lower() if parts else ""
        arguments = parts[1] if len(parts) == 2 else ""

        if command in ("/start", "/help"):
            return HELP
        if command == "/tools":
            return "\n".join(
                f"{name}{inspect.signature(function)}"
                for name, function in sorted(AVAILABLE_TOOLS.items())
            )
        if command == "/reset":
            self.conversation = None
            return "Conversation cleared."
        if command == "/portfolio":
            return await asyncio.to_thread(self._portfolio)
        if command in ("/holdings", "/pnl"):
            return await asyncio.to_thread(format_portfolio, command[1:])
        if command == "/tool":
            call = _tool_call(arguments)
            if isinstance(call, str):
                return call
            function, kwargs = call
            return _format_result(await asyncio.to_thread(function, **kwargs))
        if command in DIRECT_COMMANDS or command in ("/polymarket", "/analyze"):
            ticker = arguments.upper()
            if not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,15}", ticker):
                return f"Usage: {command} TICKER"
            if command == "/polymarket":
                report = await asyncio.to_thread(tools.get_polymarket_stock_markets, ticker, limit=3)
                return format_report(report)
            if command in DIRECT_COMMANDS:
                function = getattr(tools, DIRECT_COMMANDS[command])
                kwargs = {"limit": 5} if command == "/news" else {}
                return _format_result(await asyncio.to_thread(function, ticker, **kwargs))
            if not os.getenv("OPENAI_API_KEY"):
                return "Set OPENAI_API_KEY to use /analyze."
            summary, _ = await StructuredAgent().analyze(ticker, show_tools=False, show_model=False)
            return summary
        if command == "/local":
            if not arguments:
                return "Usage: /local QUESTION"
            agent = FreeAgent(model=os.getenv("OLLAMA_MODEL") or "qwen3:32b")
            return await agent.ask(arguments, show_model=False)
        if command.startswith("/") and command not in ("/ask", "/chat"):
            return "Unknown command. Run /help for the available commands."

        question = arguments if command in ("/ask", "/chat") else text
        if not question:
            return "Enter a question or run /help."
        if not os.getenv("OPENAI_API_KEY"):
            return "Set OPENAI_API_KEY for agent questions. Run /help to see direct commands."
        if command == "/chat":
            if self.conversation is None:
                self.conversation = ConversationAgent()
            return await self.conversation.ask(question)
        return await SimpleAgent().ask(question, show_model=False)

    def _portfolio(self) -> str:
        try:
            portfolio = load_configured_portfolio(self.portfolio_path)
        except ValueError as exc:
            return str(exc)
        return run_portfolio_check(portfolio)

    async def safe_reply(self, text: str) -> str:
        try:
            response = await self.reply(text)
        except Exception as exc:
            logger.warning("Stock request failed (%s).", type(exc).__name__)
            return "Stock request failed. Check the provider configuration and try again."
        return redact_provider_keys(response).strip() or "The tool returned an empty reply."

    async def import_document(self, token: str, document: dict) -> str:
        try:
            data = await asyncio.to_thread(_download_pdf, token, document)
            return await asyncio.to_thread(import_ibkr_pdf, data)
        except (ValueError, TelegramAPIError) as exc:
            return str(exc)
        except Exception as exc:
            logger.warning("Portfolio import failed (%s).", type(exc).__name__)
            return "Could not save the portfolio. Check the local database and try again."

    async def interactive(self) -> None:
        print("Enter a stock question or /help. Press Ctrl-D to exit.")
        while True:
            try:
                text = input("> ")
            except EOFError:
                return
            if text.strip():
                print(await self.safe_reply(text))

    async def poll(self, token: str, chat_id: str) -> None:
        identity = await asyncio.to_thread(telegram_request, token, "getMe", {})
        username = identity["result"]["username"].casefold()
        offset = None
        backoff = 1
        logger.info("Telegram bot is listening for its configured private chat.")
        while True:
            payload = {"timeout": 25, "allowed_updates": ["message"]}
            if offset is not None:
                payload["offset"] = offset
            try:
                response = await asyncio.to_thread(telegram_request, token, "getUpdates", payload, 35)
            except TelegramAPIError as exc:
                if exc.code in (401, 403, 409):
                    raise
                logger.warning("%s Retrying.", exc)
                await asyncio.sleep(exc.retry_after or backoff)
                backoff = min(backoff * 2, 30)
                continue
            backoff = 1
            for update in response["result"]:
                offset = update["update_id"] + 1
                message = update.get("message") or {}
                chat = message.get("chat") or {}
                if chat.get("type") != "private" or str(chat.get("id")) != chat_id:
                    continue
                if message.get("document"):
                    reply = await self.import_document(token, message["document"])
                else:
                    text = (message.get("text") or "").strip()
                    if not text:
                        continue
                    command = text.split(maxsplit=1)[0]
                    if command.startswith("/") and "@" in command:
                        if command.split("@", 1)[1].casefold() != username:
                            continue
                    reply = await self.safe_reply(text)
                try:
                    await asyncio.to_thread(send_telegram_message, reply, token, chat_id)
                except TelegramAPIError as exc:
                    logger.warning("%s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", metavar="MESSAGE", help="Print one reply locally.")
    mode.add_argument("--interactive", action="store_true", help="Chat in the terminal.")
    parser.add_argument("--portfolio", metavar="PATH", help="Select the portfolio JSON file.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    set_tracing_disabled(True)
    bot = StockTelegramBot(args.portfolio)
    if args.preview is not None:
        print(asyncio.run(bot.safe_reply(args.preview)))
        return
    if args.interactive:
        try:
            asyncio.run(bot.interactive())
        except KeyboardInterrupt:
            pass
        return

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id.isdecimal() or int(chat_id) <= 0:
        parser.error("Set TELEGRAM_BOT_TOKEN and a positive private TELEGRAM_CHAT_ID, or use --interactive.")
    try:
        asyncio.run(bot.poll(token, chat_id))
    except KeyboardInterrupt:
        pass
    except TelegramAPIError as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
