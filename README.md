# NAV Incident Triage Assistant
### RAG-Powered AI Tool for Mutual Fund NAV Data Feed Operations

Built by Deepak Namburi | Stack: LangChain · ChromaDB · GPT-4o · Streamlit

---

## What This Does

This tool uses Retrieval-Augmented Generation (RAG) to help operations engineers
triage and resolve NAV data feed incidents faster. Instead of hunting through runbooks
or tribal knowledge, engineers describe the incident in plain English and get:

- Likely root cause based on historical incidents
- Step-by-step resolution plan
- Estimated resolution time
- P1 escalation guidance
- Preventive measures

---

## Setup & Run (5 minutes)

### 1. Install dependencies
```bash
pip install langchain langchain-openai langchain-community chromadb openai streamlit pandas python-dotenv tiktoken
```

### 2. Add your OpenAI API key
Edit the `.env` file:
```
OPENAI_API_KEY=your_key_here
```

### 3. Ingest incident data into vector store
```bash
python ingest.py
```

### 4. Launch the app
```bash
streamlit run app.py
```

App opens at: http://localhost:8501

---

## Project Structure

```
nav_triage/
├── app.py              # Streamlit UI + RAG chain
├── ingest.py           # Load CSV → ChromaDB vector store
├── .env                # OpenAI API key (never commit this)
├── data/
│   └── incidents.csv   # 20 synthetic NAV incidents
├── chroma_db/          # Auto-created after running ingest.py
└── README.md
```

---

## Architecture

```
User Query
    │
    ▼
[Streamlit UI]
    │
    ▼
[LangChain ConversationalRetrievalChain]
    │
    ├──► [ChromaDB] ──► Semantic search → Top-K similar incidents
    │
    └──► [GPT-4o] ──► Generate triage analysis using retrieved context
    │
    ▼
[Structured Response: Root Cause + Resolution Steps + ETA]
```

---

## Example Queries to Try

- "Bloomberg feed didn't arrive by the 6PM cutoff"
- "NAV jumped 15% overnight with no market movement"  
- "Reuters feed timing out since this morning, 3 retries exhausted"
- "Fund showing stale NAV for 3 consecutive days"
- "Feed parser failing after what looks like a format change"
- "Two share classes missing from today's feed"
- "Getting duplicate records causing downstream key errors"

---

## Resume Description

**AI-Powered NAV Incident Triage Assistant** | Personal Project | 2025
- Architected RAG-based incident resolution tool using LangChain, ChromaDB, and GPT-4o
- Reduced mean time to resolution for NAV feed incidents by surfacing relevant historical resolutions in real time
- Built conversational interface with Streamlit enabling operations engineers to query incident history in plain English
- Demonstrated next-generation platform operations capability within financial services domain
