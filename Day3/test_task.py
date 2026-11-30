"""
MailPilot - Day 3 Tests
Tests agent initialization, local tool, tool invocation, invalid inputs, and live API (optional).
"""

import importlib.util
import os
import sys
import types
import unittest
from unittest.mock import patch

DAY3_DIR = os.path.dirname(os.path.abspath(__file__))


def _install_stub_packages_if_missing():
    """Install lightweight stubs only when dependencies are absent, for offline unit testing."""
    if "dotenv" not in sys.modules:
        try:
            import dotenv  # noqa: F401
        except ImportError:
            dotenv_stub = types.ModuleType("dotenv")
            dotenv_stub.load_dotenv = lambda *args, **kwargs: False
            sys.modules["dotenv"] = dotenv_stub

    if "langchain_core.tools" not in sys.modules:
        try:
            from langchain_core.tools import tool  # noqa: F401
        except ImportError:
            lc_core = sys.modules.get("langchain_core") or types.ModuleType("langchain_core")
            lc_tools = types.ModuleType("langchain_core.tools")

            class SimpleTool:
                def __init__(self, func):
                    self.func = func
                    self.name = func.__name__
                    self.description = (func.__doc__ or "").strip()

                def invoke(self, arg):
                    if isinstance(arg, dict):
                        return self.func(**arg)
                    return self.func(arg)

                def __call__(self, *args, **kwargs):
                    return self.func(*args, **kwargs)

            def tool(func):
                return SimpleTool(func)

            lc_tools.tool = tool
            lc_core.tools = lc_tools
            sys.modules["langchain_core"] = lc_core
            sys.modules["langchain_core.tools"] = lc_tools

    if "langchain_openai" not in sys.modules:
        try:
            from langchain_openai import ChatOpenAI  # noqa: F401
        except ImportError:
            lc_openai = types.ModuleType("langchain_openai")

            class ChatOpenAI:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs

            lc_openai.ChatOpenAI = ChatOpenAI
            sys.modules["langchain_openai"] = lc_openai

    if "langchain.agents" not in sys.modules:
        try:
            from langchain.agents import create_agent  # noqa: F401
        except ImportError:
            lc_pkg = types.ModuleType("langchain")
            lc_agents = types.ModuleType("langchain.agents")

            def create_agent(model, tools, system_prompt):
                return {"model": model, "tools": tools, "system_prompt": system_prompt}

            lc_agents.create_agent = create_agent
            lc_pkg.agents = lc_agents
            sys.modules["langchain"] = lc_pkg
            sys.modules["langchain.agents"] = lc_agents


_install_stub_packages_if_missing()


def _load_day3_task():
    spec = importlib.util.spec_from_file_location("day3_task", os.path.join(DAY3_DIR, "task.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


day3_task = _load_day3_task()


class FakeAIMessage:
    def __init__(self, content, tool_calls=None):
        self.type = "ai"
        self.content = content
        self.tool_calls = tool_calls or []


class FakeToolMessage:
    def __init__(self, name, content):
        self.type = "tool"
        self.name = name
        self.content = content


class FakeLangChainAgent:
    """Simulates a LangChain agent loop that can call tools and use conversation history."""

    def __init__(self, tool_obj):
        self.tool_obj = tool_obj

    def invoke(self, payload):
        messages = list(payload["messages"])
        latest = messages[-1]["content"] if isinstance(messages[-1], dict) else messages[-1].content
        history_text = " ".join(m["content"] if isinstance(m, dict) else m.content for m in messages)

        if "Explain this email." in latest:
            tool_output = self.tool_obj.invoke({"email_text": day3_task.SAMPLE_EMAIL})
            ai_call = FakeAIMessage(
                "",
                tool_calls=[{"name": self.tool_obj.name, "args": {"email_text": day3_task.SAMPLE_EMAIL}}],
            )
            tool_msg = FakeToolMessage(self.tool_obj.name, tool_output)
            final_msg = FakeAIMessage(
                "The Project Coordinator is reminding Ganesh to complete the initial machine learning "
                "project report (dataset description, preprocessing steps, and model evaluation results) "
                "and submit it by tomorrow at 5 PM."
            )
            return {"messages": messages + [ai_call, tool_msg, final_msg]}

        if latest == "What should I prepare?":
            if "machine learning project report" in history_text:
                return {
                    "messages": messages
                    + [
                        FakeAIMessage(
                            "You should prepare the initial machine learning project report including the "
                            "dataset description, preprocessing steps, and model evaluation results."
                        )
                    ]
                }
            return {"messages": messages + [FakeAIMessage("That information is unavailable.")]}

        if latest == "What is the deadline?":
            if "tomorrow at 5 PM" in history_text:
                return {"messages": messages + [FakeAIMessage("The deadline is tomorrow at 5 PM.")]}
            return {"messages": messages + [FakeAIMessage("The deadline is unavailable in our context.")]}

        if "Draft a professional reply" in latest:
            return {
                "messages": messages
                + [
                    FakeAIMessage(
                        "Subject: Re: Project Submission Reminder\n\n"
                        "Hello Project Coordinator,\n\n"
                        "Thank you for the reminder. I confirm that I have received this email and will "
                        "submit the initial machine learning project report by tomorrow at 5 PM.\n\n"
                        "Regards,\nGanesh"
                    )
                ]
            }

        if "budget" in latest.lower():
            return {
                "messages": messages
                + [FakeAIMessage("The budget information is unavailable in the email. Please clarify.")]
            }

        return {"messages": messages + [FakeAIMessage("Could you please clarify your request?")]}


class TestMailPilotDay3Mocked(unittest.TestCase):
    """[MOCKED TESTS] Verify agent initialization, local tool, tool invocation, and error handling."""

    def test_agent_initializes_with_groq_config_and_tool(self):
        """1. Agent initializes with Groq base URL, configurable model, prompt, and local tool."""
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_dummy", "GROQ_MODEL": "openai/gpt-oss-20b"}):
            with patch.object(day3_task, "ChatOpenAI") as mock_llm_cls, patch.object(
                day3_task, "create_agent"
            ) as mock_create_agent:
                mock_create_agent.return_value = "mock_agent_instance"
                built_agent, model_name = day3_task.create_mailpilot_agent()

        self.assertEqual(built_agent, "mock_agent_instance")
        self.assertEqual(model_name, "openai/gpt-oss-20b")
        mock_llm_cls.assert_called_once_with(
            model="openai/gpt-oss-20b",
            api_key="gsk_test_dummy",
            base_url=day3_task.GROQ_BASE_URL,
            temperature=0.3,
        )
        kwargs = mock_create_agent.call_args.kwargs
        self.assertEqual(kwargs["system_prompt"], day3_task.AGENT_SYSTEM_PROMPT)
        self.assertEqual(kwargs["tools"], [day3_task.inspect_email_details])

    def test_local_tool_works_independently(self):
        """2. Local tool extracts details accurately and handles empty/incomplete emails."""
        result = day3_task.inspect_email_details.invoke({"email_text": day3_task.SAMPLE_EMAIL})
        self.assertIn("Subject: Project Submission Reminder", result)
        self.assertIn("Greeting/Recipient Clue: Hello Ganesh", result)
        self.assertIn("Sender Clue: Project Coordinator", result)
        self.assertIn("tomorrow at 5 PM", result)

        minimal_result = day3_task.inspect_email_details.invoke({"email_text": "Quick hello."})
        self.assertIn("Subject: Not specified", minimal_result)
        self.assertIn("Sender Clue: Not specified", minimal_result)
        self.assertIn("No deadline mentioned", minimal_result)

        empty_result = day3_task.inspect_email_details.invoke({"email_text": "   "})
        self.assertIn("Email input is empty", empty_result)

    def test_agent_invokes_tool_and_answers_sample_scenario(self):
        """3, 4 & 5. Agent invokes local tool, answers follow-ups, and avoids inventing missing facts."""
        fake_agent = FakeLangChainAgent(day3_task.inspect_email_details)
        history = []

        r1, history = day3_task.run_agent_turn(
            fake_agent, history, f"Explain this email.\n\n{day3_task.SAMPLE_EMAIL}"
        )
        self.assertIn("machine learning project report", r1)
        self.assertTrue(any(getattr(m, "type", "") == "tool" for m in history))

        r2, history = day3_task.run_agent_turn(fake_agent, history, "What should I prepare?")
        self.assertIn("dataset description", r2)

        r3, history = day3_task.run_agent_turn(fake_agent, history, "What is the deadline?")
        self.assertIn("tomorrow at 5 PM", r3)

        r4, history = day3_task.run_agent_turn(
            fake_agent, history, "Draft a professional reply confirming that I received the email."
        )
        self.assertIn("confirm", r4.lower())

        r5, history = day3_task.run_agent_turn(
            fake_agent, history, "What is the project budget mentioned in the email?"
        )
        self.assertIn("unavailable", r5.lower())

    def test_invalid_empty_input_and_missing_key_handled_gracefully(self):
        """6. Empty input and missing GROQ_API_KEY are handled cleanly without crashing."""
        with patch("builtins.print"):
            reply, hist = day3_task.run_agent_turn(FakeLangChainAgent(day3_task.inspect_email_details), [], "   ")
        self.assertIsNone(reply)
        self.assertEqual(hist, [])

        with patch.dict(os.environ, {}, clear=True), patch.object(
            day3_task, "load_api_configuration"
        ), patch("builtins.print"):
            built_agent, model_name = day3_task.create_mailpilot_agent()
        self.assertIsNone(built_agent)
        self.assertEqual(model_name, day3_task.DEFAULT_MODEL)

    def test_api_errors_handled_gracefully(self):
        """7. Runtime API errors are caught and history stays uncorrupted."""
        class BrokenAgent:
            def invoke(self, payload):
                class AuthenticationError(Exception):
                    pass

                raise AuthenticationError("Bad key")

        with patch("builtins.print"):
            reply, updated_history = day3_task.run_agent_turn(BrokenAgent(), [], "Explain this email.")
        self.assertIsNone(reply)
        self.assertEqual(updated_history, [])


class TestMailPilotDay3LiveGroqAPI(unittest.TestCase):
    """[LIVE API TEST] Runs only when LangChain packages and GROQ_API_KEY are available."""

    def test_live_agent_sample_email_and_tool(self):
        api_key = day3_task.get_groq_api_key()
        if not api_key:
            self.skipTest("GROQ_API_KEY not set; skipping live Groq API test.")

        if not hasattr(day3_task.ChatOpenAI, "invoke"):
            self.skipTest("Real langchain-openai package not installed; skipping live Groq API test.")

        live_agent, _ = day3_task.create_mailpilot_agent()
        self.assertIsNotNone(live_agent)

        r1, history = day3_task.run_agent_turn(
            live_agent, [], f"Explain this email.\n\n{day3_task.SAMPLE_EMAIL}"
        )
        r2, history = day3_task.run_agent_turn(live_agent, history, "What is the deadline?")
        self.assertTrue(r1)
        self.assertIn("5", r2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
