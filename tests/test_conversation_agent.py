"""Check conversation history without calling a model."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from stocks_agent import ConversationAgent


class ConversationAgentTest(unittest.IsolatedAsyncioTestCase):
    async def test_conversation_followups_pass_prior_turns_to_the_model(self):
        agent = ConversationAgent(track_tickers=False)
        prior = [{"role": "user", "content": "First question"}, {"role": "assistant", "content": "First reply"}]
        runner = AsyncMock(side_effect=[
            SimpleNamespace(final_output="First reply", to_input_list=lambda: prior),
            SimpleNamespace(final_output="Second reply"),
        ])
        with patch.object(agent.runner, "run", runner):
            await agent.ask("First question", show_tools=False)
            await agent.ask("Follow-up", show_tools=False)
        self.assertEqual(runner.await_args.kwargs["input"], prior + [{"role": "user", "content": "Follow-up"}])
