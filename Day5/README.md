# MailPilot – Day 5: Memory and RAG

**MailPilot** is an AI-powered Smart Email Management Agent built as part of **Aditya University's Drive Ready – AI Agents | One Person Company (OPC) Initiative**.

**Day 5** combines **short-term & persistent memory** with **Retrieval-Augmented Generation (RAG)** using **ChromaDB**, local **HuggingFace embeddings** (`sentence-transformers/all-MiniLM-L6-v2`), and **Groq** (`openai/gpt-oss-20b`), all consolidated into `Day-5/task.py`.

---

## 1. Memory & RAG Architecture

```text
User Question
      |
      v
MailPilot Agent (LangChain + Groq ChatOpenAI)
      |
      +--> SessionMemory (active chat turns; cleared on `new`)
      +--> PersistentMemoryStore (`memory_store.json`; kept across sessions)
      +--> `search_knowledge_base` tool -> ChromaDB (`Day-5/chroma_db/`)
                                               |
                                               v
                                  Retrieved Chunks + Sources
                                               |
                                               v
                                   Grounded Answer + Citations
```

---

## 2. Folder Structure

```text
MailPilot/
├── requirements.txt    # Shared project dependencies
├── .env.example        # Shared environment variable template
└── Day-5/
    ├── task.py         # Consolidated memory, ChromaDB vector store, RAG & CLI
    ├── test_task.py    # Consolidated memory & RAG tests
    ├── documents/      # Reference knowledge base (.txt files)
    │   ├── email_faq.txt
    │   ├── email_guidelines.txt
    │   ├── meeting_guidelines.txt
    │   ├── professional_writing.txt
    │   └── project_submission.txt
    └── README.md       # Day 5 documentation
```

---

## 3. Running & Testing

From the `MailPilot` root folder:

```powershell
pip install -r requirements.txt
python Day-5/task.py
```

- **Mode `1` (Interactive Chat):** Commands: `remember <note>`, `memory`, `new`, `exit`.
- **Mode `2` (Guided Demo):** Runs Tests A–F (knowledge retrieval, project submission lookup, session memory, combined memory + RAG, missing deadline refusal, and fresh session isolation).

Run Day 5 tests:
```powershell
pytest Day-5/test_task.py
# or:
python Day-5/test_task.py
```

---

## 4. Testing Results

- `Day-5/test_task.py`: **6 mocked & real-file tests passed** (`SessionMemory`, `PersistentMemoryStore` JSON reload, combined Memory + RAG + fresh session isolation, real loading/splitting of all 5 files in `Day-5/documents/`, mocked ChromaDB cosine similarity + missing info check, missing key / invalid embedding config); **1 live RAG test skipped** (`GROQ_API_KEY` not set).

---

## 5. Day 5 Completion Checklist

- [x] Short-term `SessionMemory` + persistent `PersistentMemoryStore`
- [x] Persistent ChromaDB vector store with local HuggingFace embeddings
- [x] Source-grounded retrieval (`[Retrieved Sources: ...]`) and untrusted-doc safety rules
- [x] Consolidated into `Day-5/task.py` and `Day-5/test_task.py` while keeping `Day-5/documents/`
