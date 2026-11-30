"""
MailPilot - Day 4 Consolidated Tests
Covers Pydantic schema validation, tools, agent tool selection, Google Sheets mock/errors, and optional live Sheets.
"""

import importlib.util
import os
import sys
import types
import unittest
from unittest.mock import patch

DAY4_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    import pydantic as _real_pydantic  # noqa: F401
    from pydantic import ValidationError as RealValidationError

    REAL_PYDANTIC_AVAILABLE = True
except ImportError:
    REAL_PYDANTIC_AVAILABLE = False
    RealValidationError = Exception


def _install_offline_stubs_if_missing():
    """Install lightweight stubs only when external packages are absent, for offline unit tests."""
    if "dotenv" not in sys.modules:
        try:
            import dotenv  # noqa: F401
        except ImportError:
            dotenv_stub = types.ModuleType("dotenv")
            dotenv_stub.load_dotenv = lambda *args, **kwargs: False
            sys.modules["dotenv"] = dotenv_stub

    if "pydantic" not in sys.modules:
        pydantic_stub = types.ModuleType("pydantic")

        class ValidationError(ValueError):
            pass

        def Field(default=..., description="", default_factory=None):
            return (default, default_factory)

        class BaseModel:
            def __init__(self, **kwargs):
                for key, value in kwargs.items():
                    setattr(self, key, value)
                if not hasattr(self, "sender"):
                    self.sender = kwargs.get("sender", None)
                if not hasattr(self, "deadline"):
                    self.deadline = kwargs.get("deadline", None)
                if not hasattr(self, "action_items"):
                    self.action_items = kwargs.get("action_items", [])

            @classmethod
            def model_validate(cls, data):
                return cls(**data)

        pydantic_stub.BaseModel = BaseModel
        pydantic_stub.Field = Field
        pydantic_stub.ValidationError = ValidationError
        sys.modules["pydantic"] = pydantic_stub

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

                def invoke(self, kwargs_dict):
                    return self.func(**kwargs_dict)

            lc_tools.tool = lambda func: SimpleTool(func)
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
            lc_agents.create_agent = lambda model, tools, system_prompt: {
                "model": model,
                "tools": tools,
                "system_prompt": system_prompt,
            }
            lc_pkg.agents = lc_agents
            sys.modules["langchain"] = lc_pkg
            sys.modules["langchain.agents"] = lc_agents


_install_offline_stubs_if_missing()


def _load_day4_task():
    spec = importlib.util.spec_from_file_location("day4_task", os.path.join(DAY4_DIR, "task.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


day4_task = _load_day4_task()


@unittest.skipUnless(
    REAL_PYDANTIC_AVAILABLE,
    "pydantic not installed; install requirements.txt to run real Pydantic schema validation tests.",
)
class TestEmailAnalysisSchema(unittest.TestCase):
    """[SCHEMA TESTS] Verify real Pydantic validation rules for EmailAnalysis."""

    def test_valid_internship_email_analysis(self):
        analysis = day4_task.EmailAnalysis(
            sender="recruitment@example.com",
            subject="Internship Application Update",
            summary="Recruitment team asks the applicant to complete a Python/SQL technical assessment and confirm receipt.",
            category="Work",
            priority="Medium",
            action_required=True,
            action_items=[
                "Complete the technical assessment (Python, SQL, problem-solving)",
                "Reply to confirm receipt of the email",
            ],
            deadline="5 December 2026",
            suggested_reply=(
                "Hello Recruitment Team,\n\nThank you for the update. I confirm receipt of this email "
                "and will submit the technical assessment by 5 December 2026.\n\nRegards"
            ),
        )
        self.assertEqual(analysis.category, "Work")
        self.assertEqual(analysis.priority, "Medium")
        self.assertTrue(analysis.action_required)
        self.assertEqual(len(analysis.action_items), 2)

    def test_invalid_category_rejected(self):
        with self.assertRaises(RealValidationError):
            day4_task.EmailAnalysis(
                subject="Test",
                summary="Test summary",
                category="Newsletter",
                priority="Low",
                action_required=False,
                suggested_reply="Thank you.",
            )

    def test_invalid_priority_rejected(self):
        with self.assertRaises(RealValidationError):
            day4_task.EmailAnalysis(
                subject="Test",
                summary="Test summary",
                category="Work",
                priority="Urgent",
                action_required=True,
                suggested_reply="Thank you.",
            )

    def test_missing_optional_fields_default_cleanly(self):
        analysis = day4_task.EmailAnalysis(
            subject="General Announcement",
            summary="No action needed; informational notice only.",
            category="Other",
            priority="Low",
            action_required=False,
            suggested_reply="Thank you for the update.",
        )
        self.assertIsNone(analysis.sender)
        self.assertIsNone(analysis.deadline)
        self.assertEqual(analysis.action_items, [])


class TestGoogleSheetsMockAndErrors(unittest.TestCase):
    """[MOCKED TESTS] Verify mock mode, deduplication, missing credentials, and API errors."""

    def setUp(self):
        day4_task.reset_mock_tracker()

    def test_mock_mode_when_credentials_missing(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(day4_task, "load_api_configuration"):
            tracker, info = day4_task.get_tracker_backend()

        self.assertEqual(tracker.mode, "mock")
        self.assertIn("mock mode", info.lower())

    def test_append_search_and_duplicate_handling_in_mock_mode(self):
        tracker, _ = day4_task.get_tracker_backend(force_mock=True)

        record = {
            "Subject": "Internship Application Update",
            "Category": "Work",
            "Priority": "Medium",
            "Summary": "Complete technical assessment and confirm receipt.",
            "Action Required": "Yes",
            "Action Items": "Complete assessment; Confirm receipt",
            "Deadline": "5 December 2026",
            "Status": "Pending",
        }

        first = tracker.append_record(dict(record))
        self.assertTrue(first["ok"])
        self.assertEqual(first["status"], "appended")
        self.assertEqual(first["mode"], "mock")

        second = tracker.append_record(dict(record))
        self.assertTrue(second["ok"])
        self.assertEqual(second["status"], "duplicate")
        self.assertEqual(first["email_id"], second["email_id"])
        self.assertEqual(len(tracker.get_all_records()["records"]), 1)

        self.assertEqual(len(tracker.search_records(subject="internship")["records"]), 1)
        self.assertEqual(len(tracker.search_records(priority="Medium")["records"]), 1)
        self.assertEqual(len(tracker.search_records(priority="High")["records"]), 0)

    def test_google_sheets_api_errors_handled_gracefully(self):
        class SpreadsheetNotFound(Exception):
            pass

        class FakeCreds:
            @staticmethod
            def from_service_account_file(path, scopes):
                return "fake_creds"

        class FakeGspread:
            @staticmethod
            def authorize(creds):
                class Client:
                    def open_by_key(self, key):
                        raise SpreadsheetNotFound("Not found")

                return Client()

        tracker = day4_task.GoogleSheetsTracker(
            credentials_file="fake.json",
            spreadsheet_id="bad_sheet_id",
            gspread_module=FakeGspread,
            credentials_cls=FakeCreds,
        )

        append_res = tracker.append_record({"Subject": "Test", "Category": "Work"})
        self.assertFalse(append_res["ok"])
        self.assertEqual(append_res["status"], "error")
        self.assertIn("Spreadsheet not found", append_res["message"])

        read_res = tracker.get_all_records()
        self.assertFalse(read_res["ok"])
        self.assertEqual(read_res["records"], [])
        self.assertIn("Spreadsheet not found", read_res["message"])


class FakeStructuredLLM:
    def invoke(self, prompt_text):
        return day4_task.EmailAnalysis(
            sender="recruitment@example.com",
            subject="Internship Application Update",
            summary="Complete the Python/SQL technical assessment by 5 December 2026 and confirm receipt.",
            category="Work",
            priority="Medium",
            action_required=True,
            action_items=["Complete the technical assessment", "Confirm receipt by replying"],
            deadline="5 December 2026",
            suggested_reply="Hello Recruitment Team, thank you. I confirm receipt and will submit by 5 December 2026.",
        )


class FakeLLM:
    def with_structured_output(self, schema_cls):
        return FakeStructuredLLM()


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


class FakeDay4Agent:
    def invoke(self, payload):
        messages = list(payload["messages"])
        latest = messages[-1]["content"] if isinstance(messages[-1], dict) else messages[-1].content

        if "Analyze this email." in latest:
            out = day4_task.analyze_email_tool.invoke({"email_text": day4_task.SAMPLE_EMAIL})
            return {
                "messages": messages
                + [
                    FakeAIMessage("", tool_calls=[{"name": "analyze_email_tool"}]),
                    FakeToolMessage("analyze_email_tool", out),
                    FakeAIMessage(out),
                ]
            }

        if "Add this email to my tracker." in latest:
            out = day4_task.track_email_tool.invoke(
                {
                    "subject": "Internship Application Update",
                    "category": "Work",
                    "priority": "Medium",
                    "action_items": ["Complete the technical assessment", "Confirm receipt"],
                    "deadline": "5 December 2026",
                    "summary": "Internship technical assessment due 5 December 2026.",
                    "action_required": True,
                }
            )
            return {
                "messages": messages
                + [
                    FakeAIMessage("", tool_calls=[{"name": "track_email_tool"}]),
                    FakeToolMessage("track_email_tool", out),
                    FakeAIMessage(out),
                ]
            }

        if "Find the email about" in latest or "high-priority" in latest.lower():
            kwargs = {"subject": "internship"} if "internship" in latest.lower() else {"priority": "High"}
            out = day4_task.lookup_tracked_emails_tool.invoke(kwargs)
            return {
                "messages": messages
                + [
                    FakeAIMessage("", tool_calls=[{"name": "lookup_tracked_emails_tool"}]),
                    FakeToolMessage("lookup_tracked_emails_tool", out),
                    FakeAIMessage(out),
                ]
            }

        return {"messages": messages + [FakeAIMessage("Priority is Medium and deadline is 5 December 2026.")]}


class TestMailPilotDay4ToolsAndAgent(unittest.TestCase):
    """[MOCKED TESTS] Verify tools, deduplication, explicit-approval tool selection, and errors."""

    def setUp(self):
        day4_task.reset_mock_tracker()
        day4_task.set_analysis_llm(FakeLLM())

    def test_analyze_email_tool(self):
        with patch.dict(os.environ, {"USE_MOCK_SHEETS": "true"}):
            result = day4_task.analyze_email_tool.invoke({"email_text": day4_task.SAMPLE_EMAIL})

        self.assertIn("Sender: recruitment@example.com", result)
        self.assertIn("Subject: Internship Application Update", result)
        self.assertIn("Category: Work", result)
        self.assertIn("Priority: Medium", result)
        self.assertIn("Deadline: 5 December 2026", result)

    def test_track_and_lookup_tools_with_deduplication(self):
        with patch.dict(os.environ, {"USE_MOCK_SHEETS": "true"}):
            save_msg = day4_task.track_email_tool.invoke(
                {
                    "subject": "Internship Application Update",
                    "category": "Work",
                    "priority": "Medium",
                    "action_items": ["Complete assessment", "Confirm receipt"],
                    "deadline": "5 December 2026",
                }
            )
            self.assertIn("Recorded 'Internship Application Update'", save_msg)

            dup_msg = day4_task.track_email_tool.invoke(
                {
                    "subject": "Internship Application Update",
                    "category": "Work",
                    "priority": "Medium",
                    "action_items": ["Complete assessment", "Confirm receipt"],
                    "deadline": "5 December 2026",
                }
            )
            self.assertIn("Duplicate row skipped", dup_msg)

            lookup_subject = day4_task.lookup_tracked_emails_tool.invoke({"subject": "Internship"})
            self.assertIn("Internship Application Update", lookup_subject)

            lookup_category = day4_task.lookup_tracked_emails_tool.invoke({"category": "Work"})
            self.assertIn("Found 1 matching record(s)", lookup_category)

            bad_cat = day4_task.track_email_tool.invoke(
                {
                    "subject": "Test",
                    "category": "InvalidCat",
                    "priority": "Low",
                    "action_items": [],
                }
            )
            self.assertIn("Error: Invalid category", bad_cat)

    def test_agent_tool_selection_requires_explicit_save(self):
        fake_agent = FakeDay4Agent()

        with patch.dict(os.environ, {"USE_MOCK_SHEETS": "true"}):
            r1, history = day4_task.run_agent_turn(
                fake_agent, [], f"Analyze this email.\n\n{day4_task.SAMPLE_EMAIL}"
            )
            self.assertIn("Internship Application Update", r1)
            tracker, _ = day4_task.get_tracker_backend(force_mock=True)
            self.assertEqual(len(tracker.get_all_records()["records"]), 0)

            r2, history = day4_task.run_agent_turn(
                fake_agent, history, "What is its priority and deadline?"
            )
            self.assertIn("5 December 2026", r2)

            r3, history = day4_task.run_agent_turn(
                fake_agent, history, "Add this email to my tracker."
            )
            self.assertIn("Recorded 'Internship Application Update'", r3)
            self.assertEqual(len(tracker.get_all_records()["records"]), 1)

            r4, _ = day4_task.run_agent_turn(
                fake_agent, history, "Find the email about the internship application."
            )
            self.assertIn("Internship Application Update", r4)

    def test_missing_groq_key_and_agent_api_error(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(
            day4_task, "load_api_configuration"
        ), patch("builtins.print"):
            built_agent, _, _ = day4_task.create_mailpilot_day4_agent()
        self.assertIsNone(built_agent)

        class BrokenAgent:
            def invoke(self, payload):
                class RateLimitError(Exception):
                    pass

                raise RateLimitError("Too many requests")

        with patch("builtins.print"):
            reply, history = day4_task.run_agent_turn(BrokenAgent(), [], "Analyze this email.")
        self.assertIsNone(reply)
        self.assertEqual(history, [])


class TestGoogleSheetsLive(unittest.TestCase):
    """[LIVE GOOGLE SHEETS TEST] Runs only when real credentials and spreadsheet ID are configured."""

    def test_live_google_sheets_read_only(self):
        day4_task.load_api_configuration()
        sheet_id = os.getenv("GOOGLE_SPREADSHEET_ID", "").strip()
        creds_file = (
            os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "").strip()
            or os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
        )
        if not sheet_id or not creds_file or not os.path.exists(creds_file):
            self.skipTest("Real Google Sheets credentials not configured; skipping live test.")

        tracker, _ = day4_task.get_tracker_backend()
        if tracker.mode != "google_sheets":
            self.skipTest("gspread/google-auth unavailable or mock mode enabled; skipping live test.")

        res = tracker.get_all_records()
        self.assertTrue(res["ok"], msg=res.get("message", ""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
