"""
MailPilot - Day 2 Tests
Verifies system prompt, conversation memory, message history, session reset, exit, and error handling.
"""

import importlib.util
import os
import sys
import types
import unittest
from unittest.mock import patch

DAY2_DIR = os.path.dirname(os.path.abspath(__file__))


def _install_stub_sdks_if_missing():
    """Install lightweight stub modules only if dotenv/openai are not installed, for offline unit tests."""
    if "dotenv" not in sys.modules:
        try:
            import dotenv  # noqa: F401
        except ImportError:
            dotenv_stub = types.ModuleType("dotenv")
            dotenv_stub.load_dotenv = lambda *args, **kwargs: False
            sys.modules["dotenv"] = dotenv_stub

    if "openai" not in sys.modules:
        try:
            import openai  # noqa: F401
        except ImportError:
            openai_stub = types.ModuleType("openai")

            class OpenAI:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs

            class APIError(Exception):
                pass

            class APIConnectionError(APIError):
                pass

            class AuthenticationError(APIError):
                pass

            class RateLimitError(APIError):
                pass

            openai_stub.OpenAI = OpenAI
            openai_stub.APIError = APIError
            openai_stub.APIConnectionError = APIConnectionError
            openai_stub.AuthenticationError = AuthenticationError
            openai_stub.RateLimitError = RateLimitError
            sys.modules["openai"] = openai_stub


_install_stub_sdks_if_missing()


def _load_day2_task():
    spec = importlib.util.spec_from_file_location("day2_task", os.path.join(DAY2_DIR, "task.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


day2_task = _load_day2_task()


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeChoice:
    def __init__(self, content):
        self.message = FakeMessage(content)


class FakeResponse:
    def __init__(self, content):
        self.choices = [FakeChoice(content)]


class FakeCompletions:
    def __init__(self, responder):
        self.calls = []
        self._responder = responder

    def create(self, model, messages, temperature=0.3):
        self.calls.append({"model": model, "messages": list(messages), "temperature": temperature})
        return FakeResponse(self._responder(messages))


class FakeChat:
    def __init__(self, responder):
        self.completions = FakeCompletions(responder)


class FakeGroqClient:
    def __init__(self, responder):
        self.chat = FakeChat(responder)


class TestMailPilotDay2Mocked(unittest.TestCase):
    """[MOCKED TESTS] Verify prompts, memory, follow-ups, exit, and error handling offline."""

    def test_system_prompt_structure_and_rules(self):
        """1. System prompt defines role, responsibilities, untrusted-input rule, and format."""
        for section in ("ROLE:", "RESPONSIBILITIES:", "RULES:", "FORMAT:"):
            self.assertIn(section, day2_task.SYSTEM_PROMPT)
        self.assertIn("untrusted input", day2_task.SYSTEM_PROMPT.lower())
        self.assertIn("MailPilot", day2_task.SYSTEM_PROMPT)

    def test_memory_initialization_and_append(self):
        """2. Memory stores system prompt first and appends user/assistant dictionaries."""
        history = day2_task.create_memory(day2_task.SYSTEM_PROMPT)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["role"], "system")
        self.assertEqual(history[0]["content"], day2_task.SYSTEM_PROMPT)

        day2_task.add_user_message(history, "Explain this email.")
        day2_task.add_assistant_message(history, "This email is about a project review meeting.")

        self.assertEqual(len(history), 3)
        self.assertEqual(history[1], {"role": "user", "content": "Explain this email."})
        self.assertEqual(
            history[2],
            {"role": "assistant", "content": "This email is about a project review meeting."},
        )

    def test_follow_up_conversation_sends_full_history(self):
        """3 & 4. Follow-up questions receive earlier email context via resent message history."""
        def mock_llm(messages):
            full_text = " ".join(m["content"] for m in messages)
            latest_user = messages[-1]["content"]

            if "Explain this email." in latest_user:
                return "The Project Manager wants to review AI project progress and needs the report before tomorrow at 10 AM."
            if latest_user == "What should I prepare?":
                if "project report" in full_text:
                    return "You should prepare the AI project progress report."
                return "Information unavailable."
            if latest_user == "When is the meeting?":
                if "tomorrow's meeting at 10 AM" in full_text:
                    return "The meeting is tomorrow at 10 AM."
                return "Information unavailable."
            return "Clarification needed."

        client = FakeGroqClient(mock_llm)
        history = day2_task.create_memory(day2_task.SYSTEM_PROMPT)

        r1 = day2_task.ask_with_memory(
            client, history, f"Explain this email.\n\n{day2_task.SAMPLE_EMAIL}", "openai/gpt-oss-20b"
        )
        r2 = day2_task.ask_with_memory(client, history, "What should I prepare?", "openai/gpt-oss-20b")
        r3 = day2_task.ask_with_memory(client, history, "When is the meeting?", "openai/gpt-oss-20b")

        self.assertIn("project progress", r1)
        self.assertIn("project progress report", r2)
        self.assertIn("tomorrow at 10 AM", r3)

        third_call_messages = client.chat.completions.calls[2]["messages"]
        self.assertEqual(len(third_call_messages), 6)
        self.assertEqual(third_call_messages[0]["role"], "system")

        stateless_reply = day2_task.ask_without_memory(client, "When is the meeting?", "openai/gpt-oss-20b")
        self.assertEqual(stateless_reply, "Information unavailable.")

    def test_new_conversation_starts_with_fresh_memory(self):
        """5. Resetting memory starts a fresh conversation with only the system prompt."""
        history = day2_task.create_memory(day2_task.SYSTEM_PROMPT)
        day2_task.add_user_message(history, "Hello")
        day2_task.add_assistant_message(history, "Hi! How can I help with your email?")
        self.assertEqual(len(history), 3)

        fresh_history = day2_task.reset_memory(day2_task.SYSTEM_PROMPT)
        self.assertEqual(len(fresh_history), 1)
        self.assertEqual(fresh_history[0]["role"], "system")

    def test_exit_and_new_commands_in_chat_loop(self):
        """6. Interactive chat loop supports 'new' reset and exits cleanly on 'exit'."""
        client = FakeGroqClient(lambda msgs: "Mocked assistant reply")
        inputs = iter(["Hello MailPilot", "new", "exit"])

        with patch("builtins.print"):
            day2_task.run_chat_loop(client, "openai/gpt-oss-20b", input_fn=lambda _: next(inputs))

        self.assertEqual(len(client.chat.completions.calls), 1)

    def test_missing_api_key_and_api_errors(self):
        """7. Missing API key and API errors are handled gracefully without crashing."""
        with patch.dict(os.environ, {}, clear=True), patch.object(
            day2_task, "load_api_configuration"
        ), patch("builtins.print"):
            client = day2_task.get_groq_client()
            self.assertIsNone(client)

        class ErrorClient:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        raise day2_task.AuthenticationError("Invalid key")

        history = day2_task.create_memory(day2_task.SYSTEM_PROMPT)
        with patch("builtins.print"):
            result = day2_task.ask_with_memory(ErrorClient(), history, "Explain this email.", "openai/gpt-oss-20b")
        self.assertIsNone(result)
        self.assertEqual(len(history), 1)


class TestMailPilotDay2LiveGroqAPI(unittest.TestCase):
    """[LIVE API TEST] Runs only when GROQ_API_KEY and real SDKs are available."""

    def test_live_sample_email_conversation(self):
        day2_task.load_api_configuration()
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            self.skipTest("GROQ_API_KEY not set; skipping live Groq API test.")

        client = day2_task.get_groq_client()
        if client is None or not hasattr(client, "chat"):
            self.skipTest("Real OpenAI SDK client unavailable; skipping live Groq API test.")

        model_name = day2_task.get_model_name()
        history = day2_task.create_memory(day2_task.SYSTEM_PROMPT)

        r1 = day2_task.ask_with_memory(
            client, history, f"Explain this email.\n\n{day2_task.SAMPLE_EMAIL}", model_name
        )
        r2 = day2_task.ask_with_memory(client, history, "What should I prepare?", model_name)
        r3 = day2_task.ask_with_memory(client, history, "When is the meeting?", model_name)

        self.assertTrue(r1)
        self.assertIn("report", r2.lower())
        self.assertIn("10", r3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
