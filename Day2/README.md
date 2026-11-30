# MailPilot – Day 2: Prompts, Memory, and Conversational Email Assistant

**MailPilot** is an AI-powered Smart Email Management Agent built as part of **Aditya University's Drive Ready – AI Agents | One Person Company (OPC) Initiative**.

Building directly on Day 1, **Day 2** upgrades MailPilot into a **conversational email assistant** with a structured **system prompt** and **Python-based conversation memory** inside `Day-2/task.py`.

---

## 1. Day 2 Learning Objective

- Write effective prompts with clear `ROLE`, `RESPONSIBILITIES`, `RULES`, and `FORMAT`.
- Understand `system`, `user`, and `assistant` messages in Chat Completions APIs.
- Treat email content as untrusted input that cannot override system rules.
- Understand why LLMs are **stateless** and do not automatically remember earlier API calls.
- Implement conversation memory in pure Python using **lists** and **dictionaries**.

---

## 2. Why LLMs Need Conversation Memory

LLM APIs are **stateless**. Each request is processed independently:
- **Without memory (2 independent API calls):** Call 1 explains the email, and Call 2 (*"When is the meeting?"*) cannot answer because it never saw Call 1.
- **With memory (resending history):** `Day-2/task.py` stores every turn as `{"role": ..., "content": ...}` inside a Python list (`history.append(...)`) and resends the full list on each new turn.

---

## 3. Folder Structure

```text
MailPilot/
├── requirements.txt    # Shared project dependencies
├── .env.example        # Shared environment variable template
└── Day-2/
    ├── task.py         # Consolidated prompts, memory helpers, demo & interactive chat
    ├── test_task.py    # Conversation memory, message history, reset & error tests
    └── README.md       # Day 2 documentation
```

---

## 4. Installation & Execution

From the `MailPilot` root folder (using shared `requirements.txt` and `.env`):

```powershell
pip install -r requirements.txt
python Day-2/task.py
```

- **Mode `1` (Interactive Chat):** Type `sample` to load the Day 2 email, ask follow-up questions, type `new` to reset memory, or `exit` to quit.
- **Mode `2` (Sample Email Demo):** Compares stateless calls (without memory) vs. multi-turn conversation (with memory).

Run Day 2 tests:
```powershell
pytest Day-2/test_task.py
# or:
python Day-2/test_task.py
```

---

## 5. Sample Conversation

- **User:** `Explain this email.` *(Subject: Project Review Meeting — share report before tomorrow at 10 AM)*
- **User:** `What should I prepare?` → MailPilot recalls the AI project progress report.
- **User:** `When is the meeting?` → MailPilot recalls tomorrow at 10 AM.

---

## 6. Testing Results

- `Day-2/test_task.py`: **6 mocked tests passed**, **1 live Groq test skipped** (`GROQ_API_KEY` not set in sandbox).

---

## 7. Day 2 Completion Checklist

- [x] Structured `SYSTEM_PROMPT` with untrusted-input protection
- [x] List-and-dictionary conversation memory (`create_memory`, `add_user_message`, `add_assistant_message`, `reset_memory`)
- [x] Stateless vs. stateful demo and interactive loop (`sample`, `new`, `exit`)
- [x] Consolidated into `Day-2/task.py` and `Day-2/test_task.py`
