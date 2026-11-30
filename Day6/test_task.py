"""
MailPilot - Day 6 Consolidated Tests
Tests graph initialization, individual nodes, state updates, conditional routing,
Tests A–E, error handling, and optional live LangGraph + Groq execution.
"""

import importlib.util
import os
import sys
import types
import unittest
from unittest.mock import patch

DAY6_DIR = os.path.dirname(os.path.abspath(__file__))


def _install_offline_stubs_if_missing():
    """Install lightweight stubs only when external packages are absent, for offline unit tests."""
    if "dotenv" not in sys.modules:
        try:
            import dotenv  # noqa: F401
        except ImportError:
            d = types.ModuleType("dotenv")
            d.load_dotenv = lambda *a, **kw: False
            sys.modules["dotenv"] = d

    if "pydantic" not in sys.modules:
        try:
            import pydantic  # noqa: F401
        except ImportError:
            p = types.ModuleType("pydantic")

            class BaseModel:
                def __init__(self, **kwargs):
                    for k, v in kwargs.items():
                        setattr(self, k, v)

                @classmethod
                def model_validate(cls, data):
                    return cls(**data)

            p.BaseModel = BaseModel
            p.Field = lambda default=..., description="", default_factory=None: (default, default_factory)
            sys.modules["pydantic"] = p

    if "langchain_openai" not in sys.modules:
        try:
            from langchain_openai import ChatOpenAI  # noqa: F401
        except ImportError:
            lo = types.ModuleType("langchain_openai")

            class ChatOpenAI:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs

            lo.ChatOpenAI = ChatOpenAI
            sys.modules["langchain_openai"] = lo

    for mod_name, attrs in (
        ("langchain_chroma", {"Chroma": object}),
        ("langchain_huggingface", {"HuggingFaceEmbeddings": object}),
        ("langchain_text_splitters", {"RecursiveCharacterTextSplitter": object}),
    ):
        if mod_name not in sys.modules:
            try:
                __import__(mod_name)
            except ImportError:
                m = types.ModuleType(mod_name)
                for k, v in attrs.items():
                    setattr(m, k, v)
                sys.modules[mod_name] = m

    if "langchain_core.documents" not in sys.modules:
        try:
            from langchain_core.documents import Document  # noqa: F401
        except ImportError:
            lc_core = sys.modules.get("langchain_core") or types.ModuleType("langchain_core")
            lc_docs = types.ModuleType("langchain_core.documents")
            lc_tools = types.ModuleType("langchain_core.tools")
            lc_docs.Document = object
            lc_tools.tool = lambda f: f
            lc_core.documents = lc_docs
            lc_core.tools = lc_tools
            sys.modules["langchain_core"] = lc_core
            sys.modules["langchain_core.documents"] = lc_docs
            sys.modules["langchain_core.tools"] = lc_tools

    if "langchain.agents" not in sys.modules:
        try:
            from langchain.agents import create_agent  # noqa: F401
        except ImportError:
            lc_pkg = types.ModuleType("langchain")
            lc_agents = types.ModuleType("langchain.agents")
            lc_agents.create_agent = lambda **kw: kw
            lc_pkg.agents = lc_agents
            sys.modules["langchain"] = lc_pkg
            sys.modules["langchain.agents"] = lc_agents

    if "langgraph.graph" not in sys.modules:
        try:
            from langgraph.graph import END, START, StateGraph  # noqa: F401
        except ImportError:
            lg = types.ModuleType("langgraph")
            lg_graph = types.ModuleType("langgraph.graph")
            START = "__start__"
            END = "__end__"

            class CompiledFakeGraph:
                def __init__(self, nodes, edges, cond_edges):
                    self.nodes = nodes
                    self.edges = edges
                    self.cond_edges = cond_edges

                def invoke(self, initial_state):
                    state = dict(initial_state)
                    current = self.edges[START]
                    steps = 0
                    while current != END:
                        steps += 1
                        if steps > 30:
                            raise RuntimeError("Infinite loop detected in workflow.")
                        updates = self.nodes[current](state)
                        if updates:
                            state.update(updates)
                        if current in self.cond_edges:
                            router_fn, path_map = self.cond_edges[current]
                            key = router_fn(state)
                            current = path_map[key]
                        else:
                            current = self.edges[current]
                    return state

            class StateGraph:
                def __init__(self, state_schema):
                    self.state_schema = state_schema
                    self.nodes = {}
                    self.edges = {}
                    self.cond_edges = {}

                def add_node(self, name, fn):
                    self.nodes[name] = fn

                def add_edge(self, src, dst):
                    self.edges[src] = dst

                def add_conditional_edges(self, src, router_fn, path_map):
                    self.cond_edges[src] = (router_fn, path_map)

                def compile(self):
                    return CompiledFakeGraph(self.nodes, self.edges, self.cond_edges)

            lg_graph.START = START
            lg_graph.END = END
            lg_graph.StateGraph = StateGraph
            lg.graph = lg_graph
            sys.modules["langgraph"] = lg
            sys.modules["langgraph.graph"] = lg_graph


_install_offline_stubs_if_missing()


def _load_day6_task():
    spec = importlib.util.spec_from_file_location("day6_task", os.path.join(DAY6_DIR, "task.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


day6_task = _load_day6_task()


class FakeStructuredWrapper:
    def __init__(self, schema_cls, responder):
        self.schema_cls = schema_cls
        self.responder = responder

    def invoke(self, messages):
        return self.responder(self.schema_cls, messages)


class FakeMsg:
    def __init__(self, content):
        self.content = content


class FakeGroqLLM:
    def with_structured_output(self, schema_cls):
        return FakeStructuredWrapper(schema_cls, self._structured_response)

    def _structured_response(self, schema_cls, messages):
        user_text = messages[-1]["content"]

        if schema_cls is day6_task.ClassificationResult:
            if "Urgent Project Review" in user_text:
                return day6_task.ClassificationResult(
                    category="Work", priority="High", requires_reply=True, needs_rag=False
                )
            if "Assignment Submission Reminder" in user_text:
                return day6_task.ClassificationResult(
                    category="Education", priority="Medium", requires_reply=True, needs_rag=False
                )
            if "Special Shopping Offer" in user_text:
                return day6_task.ClassificationResult(
                    category="Promotions", priority="Low", requires_reply=False, needs_rag=False
                )
            if "Project Documentation Guidelines" in user_text:
                return day6_task.ClassificationResult(
                    category="Work", priority="Medium", requires_reply=True, needs_rag=True
                )

        if schema_cls is day6_task.AnalysisResult:
            if "Urgent Project Review" in user_text:
                return day6_task.AnalysisResult(
                    summary="Client project review is tomorrow at 10 AM; report must be completed and sent beforehand.",
                    intent="Request completion and submission of the project report before tomorrow's review.",
                    action_items=["Complete the project report", "Send the report to the team before the meeting"],
                    deadline="tomorrow at 10 AM",
                )
            if "Assignment Submission Reminder" in user_text:
                return day6_task.AnalysisResult(
                    summary="Faculty reminds student to submit Data Science assignment by Friday at 5 PM.",
                    intent="Remind student to submit the assignment with code, documentation, and screenshots.",
                    action_items=["Include code", "Include documentation", "Include output screenshots"],
                    deadline="Friday at 5 PM",
                )
            if "Special Shopping Offer" in user_text:
                return day6_task.AnalysisResult(
                    summary="Weekend store promotion offering 30% off selected products.",
                    intent="Promote a weekend retail discount.",
                    action_items=[],
                    deadline=None,
                )
            if "Project Documentation Guidelines" in user_text:
                return day6_task.AnalysisResult(
                    summary="Request to prepare project documentation following standard submission guidelines.",
                    intent="Ask recipient to prepare project documentation using standard rules.",
                    action_items=["Prepare project documentation following standard submission guidelines"],
                    deadline=None,
                )

        raise ValueError("Unexpected schema or prompt")

    def invoke(self, messages):
        user_text = messages[-1]["content"]
        if "Retrieved Reference Context" in user_text:
            return FakeMsg(
                "Hello,\n\nI will prepare the project documentation including Project Overview, "
                "Code Implementation, Requirements, Testing Evidence, and README.md.\n\nRegards"
            )
        return FakeMsg("Hello,\n\nThank you for the update. I have noted the details and will follow up.\n\nRegards")


class FakeVectorStore:
    def similarity_search_with_relevance_scores(self, query, k=3):
        class Doc:
            page_content = (
                "Include: 1. Project Overview, 2. Code Implementation, "
                "3. Requirements and Setup, 4. Testing Evidence, 5. Documentation (README.md)."
            )
            metadata = {"source": "project_submission.txt", "chunk_index": 0}

        return [(Doc(), 0.91)]


class TestDay6Workflow(unittest.TestCase):
    """[MOCKED TESTS] Verify graph, nodes, state updates, routing, and Tests A–E."""

    def setUp(self):
        self.llm = FakeGroqLLM()
        self.vs = FakeVectorStore()
        self.app = day6_task.build_mailpilot_graph(self.llm, vector_store=self.vs)

    def test_individual_nodes_and_partial_state_updates(self):
        init = day6_task.create_initial_state("Test Subject", "Hello team.")
        u1 = day6_task.email_input_node(init)
        self.assertEqual(u1["processing_status"], "input_validated")
        self.assertNotIn("category", u1)

        s_high = {"category": "Work", "deadline": "tomorrow at 10 AM", "action_items": ["Send report"]}
        u_prio = day6_task.priority_analysis_node(s_high)
        self.assertIn("HIGH PRIORITY ALERT", u_prio["priority_notes"])

        u_sum = day6_task.summary_node({"route_taken": []})
        self.assertEqual(u_sum["processing_status"], "summarized")
        self.assertEqual(u_sum["suggested_reply"], "")

    def test_conditional_routing_functions(self):
        self.assertEqual(day6_task.route_after_input({"errors": ["bad"]}), "final_output")
        self.assertEqual(day6_task.route_after_input({"errors": []}), "classification")

        self.assertEqual(day6_task.route_after_analysis({"priority": "High"}), "priority_analysis")
        self.assertEqual(
            day6_task.route_after_analysis({"priority": "Medium", "needs_rag": True}),
            "rag_retrieval",
        )
        self.assertEqual(
            day6_task.route_after_analysis({"priority": "Medium", "needs_rag": False, "requires_reply": True}),
            "reply_drafting",
        )
        self.assertEqual(
            day6_task.route_after_analysis({"priority": "Low", "needs_rag": False, "requires_reply": False}),
            "summary",
        )

    def test_scenario_a_high_priority_work_email(self):
        s = day6_task.SAMPLE_EMAILS["A"]
        result = day6_task.run_email_workflow(self.app, s["subject"], s["body"])
        out = result["final_output"]

        self.assertEqual(out["processing_status"], "completed")
        self.assertEqual(out["category"], "Work")
        self.assertEqual(out["priority"], "High")
        self.assertEqual(out["deadline"], "tomorrow at 10 AM")
        self.assertIn("priority_analysis", out["route_taken"])
        self.assertIn("reply_drafting", out["route_taken"])
        self.assertEqual(out["route_taken"][-1], "final_output")
        self.assertTrue(out["suggested_reply"])

    def test_scenario_b_education_email(self):
        s = day6_task.SAMPLE_EMAILS["B"]
        result = day6_task.run_email_workflow(self.app, s["subject"], s["body"])
        out = result["final_output"]

        self.assertEqual(out["category"], "Education")
        self.assertEqual(out["deadline"], "Friday at 5 PM")
        self.assertEqual(len(out["action_items"]), 3)
        self.assertIn("reply_drafting", out["route_taken"])

    def test_scenario_c_promotional_email_skips_rag_and_reply(self):
        s = day6_task.SAMPLE_EMAILS["C"]
        result = day6_task.run_email_workflow(self.app, s["subject"], s["body"])
        out = result["final_output"]

        self.assertEqual(out["category"], "Promotions")
        self.assertEqual(out["priority"], "Low")
        self.assertIn("summary", out["route_taken"])
        self.assertNotIn("rag_retrieval", out["route_taken"])
        self.assertNotIn("reply_drafting", out["route_taken"])
        self.assertEqual(out["suggested_reply"], "")
        self.assertEqual(out["retrieved_sources"], [])

    def test_scenario_d_rag_retrieval_email(self):
        s = day6_task.SAMPLE_EMAILS["D"]
        result = day6_task.run_email_workflow(self.app, s["subject"], s["body"])
        out = result["final_output"]

        self.assertIn("rag_retrieval", out["route_taken"])
        self.assertIn("reply_drafting", out["route_taken"])
        self.assertEqual(out["retrieved_sources"], ["project_submission.txt"])
        self.assertIn("Testing Evidence", out["suggested_reply"])

    def test_scenario_e_invalid_empty_email_and_missing_key(self):
        s = day6_task.SAMPLE_EMAILS["E"]
        result = day6_task.run_email_workflow(self.app, s["subject"], s["body"])
        out = result["final_output"]

        self.assertEqual(out["processing_status"], "failed")
        self.assertEqual(out["route_taken"], ["email_input", "final_output"])
        self.assertTrue(out["errors"])

        with patch.dict(os.environ, {}, clear=True), patch.object(
            day6_task, "load_api_configuration"
        ), patch("builtins.print"):
            llm, _ = day6_task.create_groq_llm()
        self.assertIsNone(llm)


class TestDay6LiveGroqWorkflow(unittest.TestCase):
    """[LIVE LANGGRAPH + GROQ TEST] Runs only when GROQ_API_KEY and real packages exist."""

    def test_live_workflow_promotional_email(self):
        if not day6_task.get_groq_api_key():
            self.skipTest("GROQ_API_KEY not set; skipping live Day 6 test.")
        if not hasattr(day6_task.ChatOpenAI, "invoke"):
            self.skipTest("Real langchain-openai / langgraph packages not installed; skipping live test.")

        llm, _ = day6_task.create_groq_llm()
        app = day6_task.build_mailpilot_graph(llm, vector_store=None)
        s = day6_task.SAMPLE_EMAILS["C"]
        result = day6_task.run_email_workflow(app, s["subject"], s["body"])
        self.assertEqual(result["final_output"]["category"], "Promotions")


if __name__ == "__main__":
    unittest.main(verbosity=2)
