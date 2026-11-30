# MailPilot – Day 6: Workflows, Planning & LangGraph

**MailPilot** is an AI-powered Smart Email Management Agent built as part of **Aditya University's Drive Ready – AI Agents | One Person Company (OPC) Initiative**.

**Day 6** implements a branching **LangGraph** (`StateGraph`) email-processing workflow inside `Day-6/task.py` that validates input, classifies category and priority, analyzes intent/actions/deadlines, conditionally routes tasks, optionally reuses Day 5 ChromaDB RAG, drafts safe replies, and outputs a structured result.

---

## 1. LangGraph Architecture

```mermaid
flowchart TD
    S([START]) --> IN["email_input (Node 1)"]
    IN -->|valid| CL["classification (Node 2)"]
    IN -->|validation error| FO["final_output (Node 7)"]
    CL --> AN["email_analysis (Node 3)"]
    AN -->|High Priority| PA["priority_analysis"]
    AN -->|Needs RAG| RAG["rag_retrieval (Node 5)"]
    AN -->|Needs Reply| RD["reply_drafting (Node 6)"]
    AN -->|Normal / Promo| SUM["summary"]
    PA -->|Needs RAG| RAG
    PA -->|Needs Reply| RD
    PA -->|No Reply| FO
    RAG -->|Needs Reply| RD
    RAG -->|No Reply| FO
    RD --> FO
    SUM --> FO
    FO --> E([END])
```

---

## 2. Folder Structure

```text
MailPilot/
├── requirements.txt    # Shared project dependencies
├── .env.example        # Shared environment variable template
└── Day-6/
    ├── task.py         # Consolidated StateGraph, state, nodes, routing, Day 5 RAG link & CLI
    ├── test_task.py    # Graph execution, state, routing & Tests A–E suite
    └── README.md       # Day 6 documentation
```

`Day-6/task.py` reuses `Day-5/task.py` cleanly via `importlib.util.spec_from_file_location("day5_task", ...)` without duplicating any RAG code.

---

## 3. Running & Testing

From the `MailPilot` root folder:

```powershell
pip install -r requirements.txt
python Day-6/task.py
```

- **Mode `1` (Sample Scenarios):** Runs Tests A–E (Urgent work email, Education assignment, Low-priority promo skipping RAG/reply, Project documentation RAG retrieval, and invalid empty email handling).
- **Mode `2` (Custom Email):** Enter any subject and body interactively.

Run Day 6 tests:
```powershell
pytest Day-6/test_task.py
# or:
python Day-6/test_task.py
```

---

## 4. Testing Results

- `Day-6/test_task.py`: **7 mocked unit/workflow tests passed**, **1 live LangGraph + Groq test skipped** (`GROQ_API_KEY` not set).

---

## 5. Day 6 Completion Checklist

- [x] `MailPilotState(TypedDict)` with partial node updates
- [x] `StateGraph` with `START`, `END`, and 4 conditional routing functions
- [x] Reuses Day 5 ChromaDB RAG only when `needs_rag=True`
- [x] Consolidated into `Day-6/task.py` and `Day-6/test_task.py`
