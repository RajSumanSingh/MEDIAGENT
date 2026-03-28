# 🏥 MediAgent — Autonomous AI Symptom Analyser

> Built for **Brewing Codes 4.0 Hackathon 2026** — Track: AI in Healthcare & Digital Well-Being  
> Maharishi University of Information Technology, Noida

---

## What it does

MediAgent is an autonomous AI agent that:
1. Takes a patient's symptoms as input
2. Searches a medical knowledge base using semantic search (FAISS)
3. Reasons step-by-step using a **LangChain ReAct agent** powered by **Gemini 1.5 Flash**
4. Outputs a probable condition, urgency level, specialist recommendation, and next steps

---

## Project Structure

```
mediagent/
├── app/
│   ├── __init__.py
│   ├── knowledge_base.py   # FAISS vector DB builder + search
│   ├── agent.py            # LangChain ReAct agent + tool definitions
│   ├── api.py              # FastAPI REST backend
│   └── ui.py               # Streamlit frontend
├── data/
│   └── medical_knowledge.csv   # 25 disease records with symptoms & metadata
├── models/                 # Auto-created: stores FAISS index
├── .env.example            # Copy to .env and add your API key
├── requirements.txt
└── README.md
```

---

## Quickstart — 4 steps

### Step 1 — Clone and install

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2 — Add your Gemini API key

Get a **free** API key at https://aistudio.google.com

```bash
# Copy the example env file
cp .env.example .env

# Open .env and replace the placeholder:
# GEMINI_API_KEY=your_actual_key_here 
```

### Step 3 — Build the knowledge base (run once)

```bash
python app/knowledge_base.py
```

This downloads the embedding model and builds the FAISS index. Takes ~1 minute on first run.

### Step 4 — Run the app

Open **two terminals**:

**Terminal 1 — Start the FastAPI backend:**
```bash
uvicorn app.api:app --reload --port 8000
``` 

**Terminal 2 — Start the Streamlit frontend:**
```bash
streamlit run app/ui.py
```

Open your browser at **http://localhost:8501**

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API info |
| GET | `/health` | Health check |
| POST | `/analyze` | Analyse symptoms with AI agent |
| GET | `/search?q=...` | Direct knowledge base search |

Interactive API docs: **http://localhost:8000/docs**

### Example API call

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"symptoms": "high fever, headache, rash, joint pain", "age": 28, "gender": "Male"}'
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| AI Agent Framework | LangChain (ReAct agent) |
| LLM | Google Gemini 1.5 Flash |
| Vector Database | FAISS (Facebook AI) |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Backend | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Data | Custom medical knowledge CSV |

---

## How the agent works

```
User symptoms
     │
     ▼
FastAPI /analyze endpoint
     │
     ▼
LangChain ReAct Agent (Gemini 1.5 Flash)
     │
     ├─── Tool 1: search_medical_knowledge() → FAISS semantic search
     ├─── Tool 2: assess_urgency()           → urgency level + advice
     └─── Tool 3: get_specialist_info()      → specialist details
     │
     ▼
Structured response: condition + urgency + specialist + steps
```

The agent uses the **ReAct (Reason + Act)** loop — it thinks, picks a tool, observes the result, then thinks again. This is shown step-by-step in the UI.

---

## Team

| Role | Responsibility |
|------|---------------|
| Member 1 — AI Lead | agent.py — LangChain agent, tools, prompts |
| Member 2 — Data Lead | knowledge_base.py — FAISS, embeddings, dataset |
| Member 3 — Backend/UI | api.py + ui.py — FastAPI, Streamlit, demo |

---
