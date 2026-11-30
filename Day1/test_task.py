"""
MailPilot - Day 1 Tests
Verifies input validation, missing API key handling, mocked Groq response, and API error handling.
"""

import importlib.util
import os
import sys
import types
import unittest
from unittest.mock import patch

DAY1_DIR = os.path.dirname(os.path.abspath(__file__))


def _install_stubs_if_missing():
    """Install lightweight stubs only when external SDKs are absent, for offline testing."""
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


_install_stubs_if_missing()


def _load_day1_task():
    spec = importlib.util.spec_from_file_location("day1_task", os.path.join(DAY1_DIR, "task.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


day1_task = _load_day1_task()


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _FakeClient:
    def __init__(self, reply_text="Meeting requested tomorrow at 10 AM."):
        class _Completions:
            @staticmethod
            def create(**kwargs):
                return _FakeResponse(reply_text)

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


class TestMailPilotDay1(unittest.TestCase):
    """[MOCKED TESTS] Verify Day 1 input validation, missing key, and API error handling."""

    def test_missing_api_key_returns_none(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(
            day1_task, "load_dotenv"
        ), patch("builtins.print"):
            client = day1_task.get_groq_client()
        self.assertIsNone(client)

    def test_empty_email_input_returns_none(self):
        with patch("builtins.print"):
            res = day1_task.analyze_email(_FakeClient(), "   ", day1_task.DEFAULT_MODEL)
        self.assertIsNone(res)

    def test_valid_sample_email_mocked_response(self):
        res = day1_task.analyze_email(_FakeClient(), day1_task.SAMPLE_EMAIL, day1_task.DEFAULT_MODEL)
        self.assertIn("10 AM", res)

    def test_api_authentication_error_handled_gracefully(self):
        class _AuthFailClient:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        raise day1_task.AuthenticationError("Invalid key")

        with patch("builtins.print"):
            res = day1_task.analyze_email(_AuthFailClient(), day1_task.SAMPLE_EMAIL, day1_task.DEFAULT_MODEL)
        self.assertIsNone(res)


class TestMailPilotDay1Live(unittest.TestCase):
    """[LIVE API TEST] Runs only when GROQ_API_KEY and real SDKs are configured."""

    def test_live_groq_sample_email(self):
        day1_task.load_dotenv()
        if not os.getenv("GROQ_API_KEY", "").strip():
            self.skipTest("GROQ_API_KEY not set; skipping live Day 1 API test.")
        client = day1_task.get_groq_client()
        if client is None or not hasattr(client, "chat"):
            self.skipTest("Real OpenAI SDK unavailable; skipping live Day 1 API test.")

        model_name = os.getenv("GROQ_MODEL", day1_task.DEFAULT_MODEL).strip() or day1_task.DEFAULT_MODEL
        reply = day1_task.analyze_email(client, day1_task.SAMPLE_EMAIL, model_name)
        self.assertTrue(reply)


if __name__ == "__main__":
    unittest.main(verbosity=2)
