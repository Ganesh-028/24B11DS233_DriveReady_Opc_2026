# MailPilot – Autonomous AI Email Management Agent

## 💡 Executive Summary

Managing emails efficiently is a major challenge for students, professionals, and businesses. Important messages often get buried under promotional emails, lengthy conversations, notifications, and spam. Manually reviewing emails, identifying urgent requests, drafting responses, and tracking follow-ups consumes valuable time.

**MailPilot – Smart Email Management Agent** is an intelligent, AI-powered email management system designed to automate and simplify inbox management using Large Language Models (LLMs), AI agents, and multi-agent orchestration.

The system aims to understand incoming emails, classify messages, identify priority levels, summarize lengthy conversations, generate context-aware replies, extract important tasks and deadlines, and manage follow-up reminders.

Unlike traditional email automation systems, MailPilot uses autonomous AI agents that can reason, make decisions, interact with external tools, retrieve relevant information, and coordinate tasks through structured workflows.

The application incorporates conversational memory and Retrieval-Augmented Generation (RAG) to maintain context and retrieve relevant information from previous email interactions.

A Human-in-the-Loop (HITL) approval mechanism ensures that important actions, particularly sending emails and deleting messages, remain under user control.

---

## 🔄 End-to-End Autonomous Workflow (9 Phases)

```text
┌──────────────────────────────────────────────────────────────────────┐
│                  PHASE 1: EMAIL INGESTION                            │
│       Retrieves incoming emails through the connected email API     │
└──────────────────────────────┬───────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│             PHASE 2: EMAIL UNDERSTANDING & CLASSIFICATION            │
│      Categorizes messages into work, education, personal, etc.       │
└──────────────────────────────┬───────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│               PHASE 3: PRIORITY & IMPORTANCE ANALYSIS                │
│          Identifies urgent emails, deadlines and requests            │
└──────────────────────────────┬───────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│                  PHASE 4: EMAIL SUMMARIZATION                        │
│        Extracts important information and action items               │
└──────────────────────────────┬───────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│               PHASE 5: CONTEXT-AWARE REPLY GENERATION                │
│       Generates personalized replies using LLMs and memory           │
└──────────────────────────────┬───────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│               PHASE 6: TASK & FOLLOW-UP MANAGEMENT                   │
│       Extracts deadlines, meetings and pending responses             │
└──────────────────────────────┬───────────────────────────────────────┘
                               │
                               ▼
════════════════════════════════════════════════════════════════════════
                   🛑 PHASE 7: HUMAN APPROVAL GATE
          User reviews, edits, approves or rejects AI actions.
════════════════════════════════════════════════════════════════════════
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│                   PHASE 8: ACTION EXECUTION                          │
│         Executes approved email actions using connected tools        │
└──────────────────────────────┬───────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│                PHASE 9: ANALYTICS & CONTINUOUS IMPROVEMENT            │
│       Tracks activity, user preferences and generates reports        │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 📅 12-Day Workshop Schedule & Implementation Plan

| Day | Mode | Topic | Project Milestone & Deliverable |
|:---:|:---:|:---|:---|
| **Day 1** | Online | **How LLMs Work and Your First API Call** | **LLM Integration:** Connect MailPilot with an LLM using API calls, configure Groq and understand model responses and prompt safety. |
| **Day 2** | Online | **Prompts, Memory and the Python Agents Need** | **Email Assistant Foundation:** Develop system prompts, conversation history, Python functions and a context-aware email assistant. |
| **Day 3** | Online | **Your First Agent: What an Agent Is, and LangChain** | **Email Intelligence Agent:** Build the first LangChain-powered agent capable of understanding email-related requests. |
| **Day 4** | Online | **Tools, Structured Output and Google Sheets** | **Email Extraction & Tracking:** Implement Pydantic structured outputs, tool calling and Google Sheets integration for organizing email information. |
| **Day 5** | Online | **Memory and RAG: An Agent That Remembers and Looks Things Up** | **Email Knowledge Base:** Implement ChromaDB and RAG to retrieve relevant information from previous email conversations and stored knowledge. |
| **Day 6** | Online | **Workflows, Planning and LangGraph** | **Multi-Agent Email Workflow:** Develop a stateful LangGraph workflow connecting email analysis, summarization, response generation and follow-up tasks. |
| **Day 7** | Offline / Project | **Email Integration and Data Ingestion** | **Email Ingestion Engine:** Integrate Gmail API, configure OAuth authentication, retrieve emails and extract sender, subject, timestamp and body. |
| **Day 8** | Offline / Project | **Intelligent Email Classification and Prioritization** | **Email Intelligence Engine:** Implement classification, urgency detection, importance scoring and spam identification using LLMs and structured outputs. |
| **Day 9** | Offline / Project | **AI Summarization and Smart Reply Generation** | **Communication Assistant:** Generate concise email summaries, extract key information and create personalized, context-aware reply drafts. |
| **Day 10** | Offline / Project | **Autonomous Follow-ups and Task Management** | **Follow-up Automation:** Extract deadlines, meeting information, action items and pending responses. Integrate Google Sheets for tracking. |
| **Day 11** | Offline / Project | **Human Approval, Security and Testing** | **Reliable Agent System:** Implement approval checkpoints, prompt-injection defenses, action validation, error handling and workflow testing. |
| **Day 12** | Offline / Project | **Final Integration and Demo Day** | **MailPilot Capstone:** Integrate all agents into a complete email management application and demonstrate an end-to-end autonomous workflow. |

*Note: Days 1–6 follow the supplied training curriculum. Days 7–12 are proposed implementation milestones to extend the training concepts into the MailPilot capstone.*

---

## 🛠️ Technology Stack

### Large Language Models
- `Groq API`: LLM inference and API integration.
- `GPT-OSS`: Open-weight language model integration through supported providers.
- `Llama Prompt Guard`: Prompt-injection and unsafe-input detection.

### Agent Frameworks & Orchestration
- `LangChain`: LLM integration, prompts, chains and agent development.
- `LangGraph`: Stateful workflows, planning, routing and multi-agent coordination.
- `Pydantic`: Structured data validation and output generation.

### Memory & Retrieval
- `ChromaDB`: Vector database for storing and retrieving relevant information.
- `RAG`: Context-aware information retrieval.
- `Conversation History`: Maintains relevant previous interactions.

### Tools & Integrations
- `Gmail API`: Email retrieval and approved email operations.
- `Google Sheets API`: Email task tracking and structured information storage.
- `gspread`: Python integration with Google Sheets.

### Programming & Development
- `Python`: Primary programming language.
- `Jupyter Notebook`: Interactive development and experimentation.
- `Google Colab`: Cloud-based notebook execution.
- `Git & GitHub`: Version control and project documentation.

### Future Application Development
- `FastAPI`: Backend API development.
- `React + TypeScript`: Interactive frontend dashboard.
- `PostgreSQL`: Persistent application database.

---

## 📁 Repository Structure

```text
Roll_Number_DriveReady_OPC_2026/
│
├── README.md
│
├── Day-1/
│   ├── task.py
│   ├── agenticAI_Day1_6.ipynb
│   └── README.md
│
├── Day-2/
│   ├── task.py
│   └── README.md
│
├── Day-3/
│   ├── task.py
│   └── README.md
│
├── Day-4/
│   ├── task.py
│   └── README.md
│
├── Day-5/
│   ├── task.py
│   └── README.md
│
├── Day-6/
│   ├── task.py
│   └── README.md
│
├── Day-7/
│   ├── task.py
│   └── README.md
│
├── Day-8/
│   ├── task.py
│   └── README.md
│
├── Day-9/
│   ├── task.py
│   └── README.md
│
├── Day-10/
│   ├── task.py
│   └── README.md
│
├── Day-11/
│   ├── task.py
│   └── README.md
│
└── Day-12/
    ├── task.py
    └── README.md
```

*Each day's folder contains the corresponding source code, practical exercises and a README documenting the objective, implementation, execution and output.*

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Jupyter Notebook / Google Colab
- Git and GitHub account
- Basic understanding of Python programming

### API Requirements

- [Groq API Key](https://console.groq.com/)
- Google account for Google Sheets integration.
- Google Cloud project and Gmail API access for email integration.
- Google OAuth 2.0 credentials.

### Setup Instructions

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

**3. Activate the environment on Windows**

```bash
venv\Scripts\activate
```

**4. Install the required packages**

```bash
pip install langchain langchain-groq groq pydantic
pip install langgraph chromadb gspread
```

Additional packages will be installed as required for each implementation phase.

**5. Configure API credentials**

Store API keys securely using environment variables or Google Colab Secrets.

Example:

```env
GROQ_API_KEY=your_groq_api_key
```

Do not upload API keys, OAuth tokens, credentials or `.env` files to GitHub.

**6. Open the training notebook**

```text
agenticAI_Day1_6.ipynb
```

Execute the practical exercises and implement the corresponding daily tasks.

---

## 🎯 Project Objectives

- Develop an intelligent email management application using Agentic AI.
- Understand and implement LLM API integration.
- Build context-aware AI agents using LangChain.
- Implement structured outputs and external tool integration.
- Develop memory-enabled agents using RAG and vector databases.
- Design stateful workflows using LangGraph.
- Automate email classification, summarization and reply generation.
- Extract important tasks, meetings and deadlines.
- Implement secure human approval mechanisms.
- Build a practical autonomous email management solution.

---

## 🔮 Future Enhancements

- Outlook and additional email provider integration.
- Advanced phishing and malicious attachment detection.
- Personalized email response styles.
- Intelligent calendar event scheduling.
- Multilingual email understanding.
- Adaptive email prioritization.
- Analytics dashboard for email activity.
- Voice-based email assistance.
- Advanced user preference learning.
- Secure autonomous email actions with configurable permissions.

---

## 👨‍💻 Development Approach

This project is being developed as part of the **AI Agents – One Person Company (OPC) Initiative**, under the Department of Technical Training, Aditya University.

The development process follows a practical, day-wise learning approach. Each training session introduces new concepts that are implemented, tested and documented in the corresponding GitHub folder.

The first six days establish the foundation in LLMs, prompting, memory, LangChain, tools, RAG and LangGraph. The subsequent six days extend these concepts into a complete MailPilot application.

The final objective is to combine the concepts learned throughout the program into a functional, intelligent and autonomous email management system.

**Learn. Build. Implement. Automate.**

---

## 📌 Project Status

- **Project Name:** MailPilot
- **Project Type:** Autonomous AI Email Management Agent
- **Program:** Drive Ready – AI Agents | One Person Company Initiative
- **Institution:** Aditya University
- **Department:** Department of Technical Training
- **Primary Language:** Python
- **Training Plan:** 12 Days
- **Repository:** `Roll_Number_DriveReady_OPC_2026`
- **Current Stage:** Training and Development
