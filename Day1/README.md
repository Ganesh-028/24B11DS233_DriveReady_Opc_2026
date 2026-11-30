# MailPilot – First AI Email Assistant (Day 1)

**MailPilot** is an AI-powered Smart Email Management Agent built as part of **Aditya University's Drive Ready – AI Agents | One Person Company (OPC) Initiative**.

This **Day 1** module demonstrates the foundation of AI engineering: connecting a Python application to a Large Language Model (LLM) using the **Groq API** and the **OpenAI Python SDK** to analyze a sample email and return a clear, helpful explanation.

---

## 1. Day 1 Objective

- Understand how **Large Language Models (LLMs)** work at a high level.
- Understand what an **API** is and how Python applications communicate with cloud-hosted AI models.
- Make a first working LLM API call using the **Groq API** (`https://api.groq.com/openai/v1`) and the **OpenAI Python SDK**.
- Securely load `GROQ_API_KEY` from environment variables without hardcoding secrets.
- Handle missing API keys, empty email input, and API errors gracefully.

---

## 2. What is an LLM?

A **Large Language Model (LLM)** is a deep learning model trained on vast amounts of text data to understand, generate, and reason over human language. Instead of following rigid `if/else` rules, an LLM predicts the most contextually relevant response based on the instructions (`system` prompt) and input text (`user` prompt) you send it.

---

## 3. What is an API?

An **API (Application Programming Interface)** is a structured bridge that allows two software programs to talk to each other. Your Python script sends an HTTP request over the internet (containing your API key, model name, and prompt) to Groq's server and receives the generated response back in JSON format.

---

## 4. How Groq API Works in This Project

1. Use the official **`openai` Python SDK** (`OpenAI(...)`).
2. Point `base_url` to Groq's endpoint: `https://api.groq.com/openai/v1`.
3. Load `GROQ_API_KEY` securely from `.env` or environment variables.
4. Call `client.chat.completions.create(...)` with `openai/gpt-oss-20b` (configurable via `GROQ_MODEL`), a system instruction, and the sample email.
5. Extract `response.choices[0].message.content`.

---

## 5. Folder Structure

```text
MailPilot/
├── requirements.txt    # Shared project dependencies
├── .env.example        # Shared environment variable template
├── .gitignore          # Excludes .env and secrets
└── Day-1/
    ├── task.py         # Core Day 1 Groq API script
    ├── test_task.py    # Input validation, missing key, and API error tests
    └── README.md       # Day 1 documentation
```

---

## 6. Installation & API Key Setup

From the `MailPilot` root folder:

```powershell
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` in the root folder and set your real `GROQ_API_KEY`.

---

## 7. Running & Testing

Run the Day 1 program:
```powershell
python Day-1/task.py
```

Run Day 1 tests:
```powershell
pytest Day-1/test_task.py
# or without pytest installed:
python Day-1/test_task.py
```

---

## 8. Sample Input and Expected Output

### Sample Input
```text
Subject: Meeting Schedule for Project Discussion

Hello,

We need to discuss the progress of our AI project. Please let me know whether you are available for a meeting tomorrow at 10 AM.

Regards,
Project Coordinator
```

### Example Expected Output
```text
=== MailPilot - First AI Email Assistant (Day 1) ===
...
AI Assistant Response:
--------------------------------------------------
The Project Coordinator wants to schedule a meeting tomorrow at 10:00 AM to discuss the progress of your AI project.
Action needed: Reply to confirm whether you are available tomorrow at 10:00 AM.
--------------------------------------------------
```

---

## 9. Day 1 Completion Checklist

- [x] Integrated Groq API via OpenAI Python SDK (`https://api.groq.com/openai/v1`)
- [x] Configured model `openai/gpt-oss-20b` via `GROQ_MODEL` / `DEFAULT_MODEL`
- [x] Secured `GROQ_API_KEY` using root `.env` and `.gitignore`
- [x] Handled missing API keys, empty email input, and API errors gracefully
- [x] Added unit tests in `Day-1/test_task.py`
