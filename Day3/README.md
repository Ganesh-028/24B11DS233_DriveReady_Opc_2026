# MailPilot – Day 3: Your First LangChain AI Agent

**MailPilot** is an AI-powered Smart Email Management Agent built as part of **Aditya University's Drive Ready – AI Agents | One Person Company (OPC) Initiative**.

**Day 3** introduces **LangChain** (`create_agent` + `ChatOpenAI` pointed at Groq) and gives MailPilot a local `@tool` (`inspect_email_details`) inside `Day-3/task.py`.

> **Note:** Day 3 is a learning demonstration—it never connects to Gmail or sends/modifies real emails.

---

## 1. Core Concepts

| Concept | What it is | MailPilot Example |
| :--- | :--- | :--- |
| **LLM** | Raw text-prediction model | Single prompt → single reply (Day 1) |
| **Chatbot** | LLM + system prompt + history list | Answers follow-ups using prior turns (Day 2) |
| **Chain** | Fixed code sequence (`A -> B -> C`) | Always executes identical hardcoded steps |
| **Agent** | LLM that chooses *when* to call tools | Calls `inspect_email_details` when analyzing an email, or skips it when drafting a reply (Day 3) |

---

## 2. Agent Architecture

```text
User Request -> LangChain Agent (create_agent + Groq ChatOpenAI)
             -> LLM Reasoning: Need local tool?
                |-- YES -> inspect_email_details(email_text) -> Tool Result -> Final Response
                |-- NO  ---------------------------------------------------> Final Response
```

---

## 3. Folder Structure

```text
MailPilot/
├── requirements.txt    # Shared project dependencies
├── .env.example        # Shared environment variable template
└── Day-3/
    ├── task.py         # Consolidated prompt, @tool, LangChain agent & CLI
    ├── test_task.py    # Agent init, local tool, tool invocation & error tests
    └── README.md       # Day 3 documentation
```

---

## 4. Installation, Execution & Testing

From the `MailPilot` root folder:

```powershell
pip install -r requirements.txt
python Day-3/task.py
```

- **Mode `1` (Interactive Agent Chat):** Commands: `sample`, `new`, `exit`.
- **Mode `2` (Sample Email Scenario):** Runs the `Project Submission Reminder` email scenario (`Explain`, `What should I prepare?`, `What is the deadline?`, explicit tool check, and reply draft).

Run Day 3 tests:
```powershell
pytest Day-3/test_task.py
# or:
python Day-3/test_task.py
```

---

## 5. Testing Results

- `Day-3/test_task.py`: **5 mocked tests passed**, **1 live Groq test skipped** (`GROQ_API_KEY` not set).

---

## 6. Day 3 Completion Checklist

- [x] LangChain `create_agent` + Groq `ChatOpenAI` integration
- [x] Local `@tool` (`inspect_email_details`) with no external/Gmail access
- [x] Agent system prompt with untrusted-input & no-hallucination rules
- [x] Consolidated into `Day-3/task.py` and `Day-3/test_task.py`
