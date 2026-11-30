"""
MailPilot - Day 5 Consolidated Tests
Combines memory tests (SessionMemory, PersistentMemoryStore, combined Memory + RAG, fresh session)
and RAG tests (document loading, chunking, mocked ChromaDB similarity search, source metadata, errors, optional live RAG).
"""

import importlib.util
import math
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

DAY5_DIR = os.path.dirname(os.path.abspath(__file__))


def _install_stubs_if_missing():
    """Install lightweight stubs only when external packages are absent, for offline testing."""
    if "dotenv" not in sys.modules:
        try:
            import dotenv  # noqa: F401
        except ImportError:
            dotenv_stub = types.ModuleType("dotenv")
            dotenv_stub.load_dotenv = lambda *a, **kw: False
            sys.modules["dotenv"] = dotenv_stub

    if "langchain_core.documents" not in sys.modules:
        try:
            from langchain_core.documents import Document  # noqa: F401
        except ImportError:
            lc_core = sys.modules.get("langchain_core") or types.ModuleType("langchain_core")
            lc_docs = types.ModuleType("langchain_core.documents")
            lc_tools = types.ModuleType("langchain_core.tools")

            class Document:
                def __init__(self, page_content, metadata=None):
                    self.page_content = page_content
                    self.metadata = dict(metadata or {})

            class SimpleTool:
                def __init__(self, func):
                    self.func = func
                    self.name = func.__name__

                def invoke(self, kw):
                    return self.func(**kw)

            lc_docs.Document = Document
            lc_tools.tool = lambda f: SimpleTool(f)
            lc_core.documents = lc_docs
            lc_core.tools = lc_tools
            sys.modules["langchain_core"] = lc_core
            sys.modules["langchain_core.documents"] = lc_docs
            sys.modules["langchain_core.tools"] = lc_tools

    if "langchain_text_splitters" not in sys.modules:
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: F401
        except ImportError:
            ts = types.ModuleType("langchain_text_splitters")
            from langchain_core.documents import Document

            class RecursiveCharacterTextSplitter:
                def __init__(self, chunk_size=400, chunk_overlap=50, separators=None):
                    self.chunk_size = chunk_size
                    self.chunk_overlap = chunk_overlap

                def split_documents(self, documents):
                    chunks = []
                    step = max(1, self.chunk_size - self.chunk_overlap)
                    for doc in documents:
                        text = doc.page_content
                        if len(text) <= self.chunk_size:
                            chunks.append(Document(page_content=text, metadata=dict(doc.metadata)))
                        else:
                            for start in range(0, len(text), step):
                                piece = text[start : start + self.chunk_size]
                                if piece.strip():
                                    chunks.append(Document(page_content=piece, metadata=dict(doc.metadata)))
                    return chunks

            ts.RecursiveCharacterTextSplitter = RecursiveCharacterTextSplitter
            sys.modules["langchain_text_splitters"] = ts

    if "langchain_huggingface" not in sys.modules:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings  # noqa: F401
        except ImportError:
            hf = types.ModuleType("langchain_huggingface")

            class HuggingFaceEmbeddings:
                def __init__(self, model_name="", encode_kwargs=None):
                    self.model_name = model_name
                    self.encode_kwargs = encode_kwargs or {}

            hf.HuggingFaceEmbeddings = HuggingFaceEmbeddings
            sys.modules["langchain_huggingface"] = hf

    if "langchain_chroma" not in sys.modules:
        try:
            from langchain_chroma import Chroma  # noqa: F401
        except ImportError:
            ch = types.ModuleType("langchain_chroma")

            class Chroma:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs

            ch.Chroma = Chroma
            sys.modules["langchain_chroma"] = ch

    if "langchain_openai" not in sys.modules:
        try:
            from langchain_openai import ChatOpenAI  # noqa: F401
        except ImportError:
            lo = types.ModuleType("langchain_openai")
            lo.ChatOpenAI = object
            sys.modules["langchain_openai"] = lo

    if "langchain.agents" not in sys.modules:
        try:
            from langchain.agents import create_agent  # noqa: F401
        except ImportError:
            pkg = types.ModuleType("langchain")
            agents = types.ModuleType("langchain.agents")
            agents.create_agent = lambda **kw: kw
            pkg.agents = agents
            sys.modules["langchain"] = pkg
            sys.modules["langchain.agents"] = agents


_install_stubs_if_missing()


def _load_day5_task():
    spec = importlib.util.spec_from_file_location("day5_task", os.path.join(DAY5_DIR, "task.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


day5_task = _load_day5_task()


class FakeMsg:
    def __init__(self, content):
        self.content = content


class FakeMemoryRAGAgent:
    """[MOCKED] Simulates MailPilotRAGAssistant's LangChain agent combining memory + RAG."""

    def __init__(self, rag_tool):
        self.rag_tool = rag_tool

    def invoke(self, payload):
        messages = payload["messages"]
        all_text = "\n".join(m["content"] for m in messages)
        latest = messages[-1]["content"]

        if "My project is MailPilot." in latest:
            return {"messages": [FakeMsg("Got it! I will remember that your project is MailPilot.")]}

        if latest == "What is the name of my project?":
            if "My project is MailPilot." in all_text:
                return {"messages": [FakeMsg("Your project is named MailPilot.")]}
            return {"messages": [FakeMsg("You haven't told me your project name in this session.")]}

        if "email guidelines should i follow for this project" in latest.lower():
            retrieved = self.rag_tool.invoke({"query": "email reply guidelines"})
            if "MailPilot" in all_text and "NO_RELEVANT_DOCUMENTS_FOUND" not in retrieved:
                return {
                    "messages": [
                        FakeMsg(
                            "For your MailPilot project, follow these email guidelines:\n"
                            + retrieved
                        )
                    ]
                }

        if "preferred tone" in latest.lower():
            project_part = (
                "Your project is MailPilot."
                if "My project is MailPilot." in all_text
                else "I do not know your project name in this new session."
            )
            tone_part = (
                "Your saved preferred tone is polite and concise."
                if "preferred_tone: polite and concise" in all_text
                else "No preferred tone saved."
            )
            return {"messages": [FakeMsg(f"{project_part} {tone_part}")]}

        return {"messages": [FakeMsg("Ready to help.")]}


class TestDay5Memory(unittest.TestCase):
    """[MOCKED & LOCAL FILE TESTS] Verify short-term, persistent, and combined Memory + RAG."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.mem_file = os.path.join(self.temp_dir.name, "test_memory_store.json")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_session_memory_append_and_clear(self):
        sm = day5_task.SessionMemory()
        sm.add_user_message("My project is MailPilot.")
        sm.add_assistant_message("Noted!")
        self.assertEqual(len(sm.get_messages()), 2)

        sm.clear()
        self.assertEqual(sm.get_messages(), [])

    def test_persistent_memory_survives_reload(self):
        store1 = day5_task.PersistentMemoryStore(file_path=self.mem_file)
        store1.set_preference("preferred_tone", "polite and concise")
        store1.save_note("Focus on Agentic AI training demos")
        store1.save_note("Focus on Agentic AI training demos")

        store2 = day5_task.PersistentMemoryStore(file_path=self.mem_file)
        summary = store2.get_context_summary()
        self.assertIn("preferred_tone: polite and concise", summary)
        self.assertEqual(store2.data["notes"].count("Focus on Agentic AI training demos"), 1)

        store2.clear_all()
        self.assertEqual(store2.get_context_summary(), "")

    def test_combined_memory_rag_and_fresh_session_isolation(self):
        class FakeVectorStore:
            def similarity_search_with_relevance_scores(self, query, k=3):
                class Doc:
                    def __init__(self, text, source):
                        self.page_content = text
                        self.metadata = {"source": source, "chunk_index": 0}

                return [(Doc("Acknowledge receipt within 24 hours.", "email_guidelines.txt"), 0.85)]

        tracker = []
        rag_tool = day5_task.create_rag_tool(FakeVectorStore(), tracker)
        fake_agent = FakeMemoryRAGAgent(rag_tool)
        sm = day5_task.SessionMemory()
        pm = day5_task.PersistentMemoryStore(file_path=self.mem_file)

        assistant = day5_task.MailPilotRAGAssistant(
            agent=fake_agent,
            model_name="openai/gpt-oss-20b",
            vector_store=FakeVectorStore(),
            session_memory=sm,
            persistent_memory=pm,
            retrieval_tracker=tracker,
        )
        assistant.remember_preference("preferred_tone", "polite and concise")

        r1, s1 = assistant.ask("My project is MailPilot.")
        self.assertEqual(s1, [])
        r2, _ = assistant.ask("What is the name of my project?")
        self.assertIn("MailPilot", r2)

        r3, s3 = assistant.ask("What email guidelines should I follow for this project?")
        self.assertIn("MailPilot", r3)
        self.assertIn("email_guidelines.txt", s3)

        assistant.start_new_session()
        self.assertEqual(assistant.session_memory.get_messages(), [])

        r4, _ = assistant.ask("What is the name of my project, and what preferred tone is saved?")
        self.assertIn("do not know your project name", r4.lower())
        self.assertIn("polite and concise", r4.lower())


def _toy_embed(text):
    tokens = set(text.lower().replace(".", "").replace(",", "").split())
    vocab = [
        ("writing", "professional", "rules", "subject", "tone", "polite", "greeting", "closing"),
        ("project", "submission", "include", "sections", "overview", "documentation", "readme"),
        ("meeting", "agenda", "attendance", "reports", "schedule"),
        ("reply", "acknowledge", "promptly", "timeline", "24"),
        ("deadline", "missing", "clarify", "untrusted", "faq"),
    ]
    vec = [float(sum(1 for w in group if w in tokens)) for group in vocab]
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else [0.0] * len(vocab)


class InMemoryFakeChroma:
    def __init__(self, collection_name="", embedding_function=None, persist_directory=""):
        self.collection_name = collection_name
        self.embedding_function = embedding_function
        self.persist_directory = persist_directory
        self._docs = []
        self._vectors = []

        class _Collection:
            def __init__(self, parent):
                self._parent = parent

            def count(self):
                return len(self._parent._docs)

        self._collection = _Collection(self)

    def add_documents(self, docs):
        for doc in docs:
            self._docs.append(doc)
            self._vectors.append(_toy_embed(doc.page_content))

    def get(self):
        return {"ids": [str(i) for i in range(len(self._docs))]}

    def delete(self, ids):
        self._docs.clear()
        self._vectors.clear()

    def similarity_search_with_relevance_scores(self, query, k=3):
        q_vec = _toy_embed(query)
        scored = []
        for doc, d_vec in zip(self._docs, self._vectors):
            score = sum(a * b for a, b in zip(q_vec, d_vec))
            scored.append((doc, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]


class TestDay5RAGMocked(unittest.TestCase):
    """[MOCKED & LOCAL FILE TESTS] Verify document loading, splitting, Chroma storage, RAG & errors."""

    def test_load_and_split_real_documents_with_metadata(self):
        docs = day5_task.load_documents(day5_task.DEFAULT_DOCS_DIR)
        sources = {d.metadata["source"] for d in docs}
        self.assertEqual(
            sources,
            {
                "email_faq.txt",
                "email_guidelines.txt",
                "meeting_guidelines.txt",
                "professional_writing.txt",
                "project_submission.txt",
            },
        )

        chunks = day5_task.split_documents(docs, chunk_size=250, chunk_overlap=40)
        self.assertGreater(len(chunks), len(docs))
        for chunk in chunks:
            self.assertIn("source", chunk.metadata)
            self.assertIn("chunk_index", chunk.metadata)

    def test_chromadb_persistence_and_similarity_search(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            fake_store = InMemoryFakeChroma(persist_directory=tmp_dir)

            with patch.object(day5_task, "Chroma", return_value=fake_store), patch.object(
                day5_task, "create_embeddings", return_value="mock_embeddings"
            ):
                store1, msg1 = day5_task.build_or_load_vector_store(
                    documents_dir=day5_task.DEFAULT_DOCS_DIR,
                    persist_directory=tmp_dir,
                )
                self.assertIn("Indexed", msg1)
                self.assertGreater(store1._collection.count(), 0)

                _, msg2 = day5_task.build_or_load_vector_store(
                    documents_dir=day5_task.DEFAULT_DOCS_DIR,
                    persist_directory=tmp_dir,
                )
                self.assertIn("Loaded existing ChromaDB", msg2)

            res_a = day5_task.retrieve_relevant_chunks(
                fake_store, "What are the rules for writing a professional email?", k=2, score_threshold=0.25
            )
            self.assertTrue(res_a)
            self.assertEqual(res_a[0]["source"], "professional_writing.txt")

            res_b = day5_task.retrieve_relevant_chunks(
                fake_store, "What should I include in my project submission?", k=2, score_threshold=0.25
            )
            self.assertTrue(res_b)
            self.assertEqual(res_b[0]["source"], "project_submission.txt")

            tracker = []
            rag_tool = day5_task.create_rag_tool(fake_store, tracker)
            missing_out = rag_tool.invoke(
                {"query": "What is the official submission deadline for my university?"}
            )
            self.assertNotIn("2026", missing_out)

            unrelated = day5_task.retrieve_relevant_chunks(
                fake_store, "What is the cafeteria lunch menu?", k=2, score_threshold=0.25
            )
            self.assertEqual(unrelated, [])
            no_docs_msg = rag_tool.invoke({"query": "What is the cafeteria lunch menu?"})
            self.assertIn("NO_RELEVANT_DOCUMENTS_FOUND", no_docs_msg)

    def test_missing_api_key_and_invalid_embedding_config(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(
            day5_task, "load_api_configuration"
        ), patch("builtins.print"):
            assistant, status = day5_task.initialize_mailpilot_day5()
        self.assertIsNone(assistant)
        self.assertIn("Missing GROQ_API_KEY", status)

        with self.assertRaises(ValueError):
            day5_task.create_embeddings(model_name="   ")


class TestDay5LiveRAG(unittest.TestCase):
    """[LIVE RAG + GROQ TEST] Runs only when GROQ_API_KEY and real LangChain/Chroma/HF packages are installed."""

    def test_live_rag_initialization_and_query(self):
        if not day5_task.get_groq_api_key():
            self.skipTest("GROQ_API_KEY not set; skipping live Day 5 test.")

        if not hasattr(day5_task.HuggingFaceEmbeddings, "embed_query"):
            self.skipTest("Real langchain-huggingface / chromadb packages not installed; skipping live test.")

        with tempfile.TemporaryDirectory() as tmp_dir:
            assistant, _ = day5_task.initialize_mailpilot_day5(
                force_rebuild=True,
                memory_file=os.path.join(tmp_dir, "live_mem.json"),
            )
            self.assertIsNotNone(assistant)
            reply, sources = assistant.ask("What are the rules for writing a professional email?")
            self.assertTrue(reply)
            self.assertIn("professional_writing.txt", sources)


if __name__ == "__main__":
    unittest.main(verbosity=2)
