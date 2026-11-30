# MailPilot – Day 4: Tools, Pydantic & Google Sheets

**MailPilot** is an AI-powered Smart Email Management Agent built as part of **Aditya University's Drive Ready – AI Agents | One Person Company (OPC) Initiative**.

**Day 4** adds **Pydantic structured email extraction (`EmailAnalysis`)**, **three specialized LangChain tools**, and **Google Sheets `Email_Tracker` integration** (with SHA-256 deduplication and an offline mock mode) inside `Day-4/task.py`.

---

## 1. Key Components

- **Pydantic Schema (`EmailAnalysis`):** Validates `sender`, `subject`, `summary`, `category` (`Work`, `Education`, `Personal`, `Finance`, `Promotion`, `Other`), `priority` (`High`, `Medium`, `Low`), `action_required`, `action_items`, `deadline`, and `suggested_reply`.
- **Three LangChain Tools:**
  1. `analyze_email_tool`: Extracts validated structured fields via `llm.with_structured_output(EmailAnalysis)`.
  2. `track_email_tool`: Saves approved records to `Email_Tracker` (called **only** when the user explicitly requests tracking).
  3. `lookup_tracked_emails_tool`: Searches recorded entries by `subject`, `category`, or `priority`.
- **Google Sheets (`Email_Tracker` tab):** Uses a Google Cloud service account (`gspread` + `google-auth`), skips duplicate `Email ID` rows, and falls back to `MockEmailTracker` when credentials are unavailable.

---

## 2. Architecture

```text
User -> MailPilot Agent -> Pydantic Email Analysis (EmailAnalysis)
     -> Tools (analyze / explicit track / lookup)
     -> Google Sheets (Email_Tracker tab or Mock mode) -> Agent Response
```

---

## 3. Folder Structure

```text
MailPilot/
├── requirements.txt    # Shared project dependencies
├── .env.example        # Shared environment variable template (Groq + Sheets)
├── .gitignore          # Protects .env and service-account JSON keys
└── Day-4/
    ├── task.py         # Consolidated Pydantic schema, Google Sheets, 3 tools & agent
    ├── test_task.py    # Schema, Google Sheets mock/errors & tool-selection tests
    └── README.md       # Day 4 documentation
```

---

## 4. Google Sheets Setup & Execution

1. Enable **Google Sheets API** in Google Cloud Console, create a **Service Account**, download its JSON key, and keep it outside Git.
2. Create a Google Sheet, copy its `<SPREADSHEET_ID>`, and **Share** it (Editor access) with the service account's `client_email`.
3. Set `GROQ_API_KEY`, `GOOGLE_SPREADSHEET_ID`, and `GOOGLE_SERVICE_ACCOUNT_FILE` in the root `.env` (or leave Sheets variables blank / `USE_MOCK_SHEETS=true` for offline mock mode).

Run the Day 4 application and tests:
```powershell
python Day-4/task.py
pytest Day-4/test_task.py
# or:
python Day-4/test_task.py
```

---

## 5. Testing Results

- `Day-4/test_task.py`: **7 mocked tests passed** (mock Sheets fallback, append/search/dedup, mocked `SpreadsheetNotFound` error, `analyze_email_tool`, `track_email_tool` + `lookup_tracked_emails_tool`, explicit-save guardrail, and agent API error handling); **4 real Pydantic schema tests skipped** (`pydantic` not installed in sandbox) and **1 live Google Sheets test skipped** (credentials not configured).

---

## 6. Day 4 Completion Checklist

- [x] `EmailAnalysis` Pydantic schema with `Literal` validation
- [x] `analyze_email_tool`, `track_email_tool`, and `lookup_tracked_emails_tool`
- [x] Google Sheets `Email_Tracker` client + deduplication + mock fallback
- [x] Consolidated into `Day-4/task.py` and `Day-4/test_task.py`
