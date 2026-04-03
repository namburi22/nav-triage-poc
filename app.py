"""
app.py - NAV Incident Triage Assistant
RAG-powered chatbot for mutual fund NAV data feed incident resolution
Built with: LangChain + ChromaDB + GPT-4o + Streamlit
Cloud version - builds vector store in memory at startup from CSV
"""

import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NAV Incident Triage Assistant",
    page_icon="📊",
    layout="wide"
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header { font-size: 28px; font-weight: bold; color: #1F4E79; margin-bottom: 4px; }
    .sub-header { font-size: 14px; color: #555; margin-bottom: 24px; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">📊 NAV Incident Triage Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-powered resolution guidance for mutual fund NAV data feed incidents · Powered by RAG + GPT-4o</div>', unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔍 How to use")
    st.markdown("""
    Describe your NAV incident and get instant triage guidance based on historical resolutions.

    **Example queries:**
    - *Bloomberg feed didn't arrive by cutoff*
    - *NAV jumped 12% with no market movement*
    - *Reuters feed timing out since this morning*
    - *Fund showing stale NAV for 3 days*
    - *Feed parser failing after format change*
    """)

    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    top_k = st.slider("Similar incidents to retrieve", 2, 6, 3)
    show_sources = st.checkbox("Show source incidents", value=True)

    st.markdown("---")
    st.markdown("Built by Deepak Namburi · RAG POC v1.0")
    st.markdown("Stack: LangChain · ChromaDB · GPT-4o · Streamlit")

    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

# ── Load incidents from CSV into Documents ────────────────────────────────────
def load_documents(csv_path: str) -> list:
    df = pd.read_csv(csv_path)
    documents = []
    for _, row in df.iterrows():
        content = f"""
Incident ID: {row['incident_id']}
Date: {row['date']}
Fund: {row['fund_name']}
Feed Source: {row['feed_source']}
Issue Type: {row['issue_type']}
Severity: {row['severity']}
Description: {row['description']}
Root Cause: {row['root_cause']}
Resolution: {row['resolution']}
Resolution Time: {row['resolution_time_mins']} minutes
        """.strip()

        documents.append(Document(
            page_content=content,
            metadata={
                "incident_id": row['incident_id'],
                "fund": row['fund_name'],
                "feed_source": row['feed_source'],
                "issue_type": row['issue_type'],
                "severity": row['severity'],
                "resolution_time_mins": int(row['resolution_time_mins'])
            }
        ))
    return documents

# ── Build in-memory vector store (cached so it only runs once) ────────────────
@st.cache_resource
def load_vectorstore():
    api_key = os.environ.get("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY", "")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=api_key)

    csv_path = "./data/incidents.csv"
    if not os.path.exists(csv_path):
        st.error("incidents.csv not found in data/ folder.")
        st.stop()

    documents = load_documents(csv_path)
    vectorstore = Chroma.from_documents(documents=documents, embedding=embeddings)
    return vectorstore

# ── Build RAG chain ───────────────────────────────────────────────────────────
@st.cache_resource
def build_chain(_vectorstore, top_k=3):
    api_key = os.environ.get("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY", "")
    llm = ChatOpenAI(model="gpt-4o", temperature=0.2, openai_api_key=api_key)
    retriever = _vectorstore.as_retriever(search_kwargs={"k": top_k})

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert NAV (Net Asset Value) incident triage assistant for a mutual fund investment platform.

Your job is to help operations engineers quickly diagnose and resolve NAV data feed incidents.

When analyzing an incident:
1. Identify the most likely root cause based on similar historical incidents
2. Provide a clear step-by-step resolution plan
3. Estimate resolution time based on past incidents
4. Flag if this is a P1 (critical) situation requiring immediate escalation
5. Suggest preventive measures to avoid recurrence

Always be concise, specific, and actionable.

Retrieved historical incidents for context:
{context}"""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])

    def format_docs(docs):
        return "\n\n---\n\n".join([doc.page_content for doc in docs])

    chain = (
        RunnablePassthrough.assign(
            context=lambda x: format_docs(retriever.invoke(x["question"]))
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever

# ── Initialize session state ──────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.chat_history = []
    st.session_state.messages.append({
        "role": "assistant",
        "content": "👋 Hello! I'm your NAV Incident Triage Assistant.\n\nDescribe the incident you're seeing — feed delays, missing NAVs, price spikes, format errors — and I'll pull from historical resolutions to help you triage and resolve it quickly."
    })

# ── Load resources ────────────────────────────────────────────────────────────
with st.spinner("Loading incident knowledge base..."):
    vectorstore = load_vectorstore()

chain, retriever = build_chain(vectorstore, top_k)

# ── Display chat history ──────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and show_sources and msg["sources"]:
            with st.expander(f"📂 {len(msg['sources'])} similar incidents retrieved"):
                for i, src in enumerate(msg["sources"], 1):
                    meta = src.metadata
                    st.markdown(f"""
**{i}. {meta.get('incident_id', 'N/A')}** — {meta.get('fund', '')}
🔴 Severity: `{meta.get('severity', '')}` · Issue: `{meta.get('issue_type', '')}` · Feed: `{meta.get('feed_source', '')}` · ⏱ {meta.get('resolution_time_mins', '')} mins
""")

# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Describe the NAV incident..."):

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing incident..."):
            try:
                sources = retriever.invoke(prompt)

                answer = chain.invoke({
                    "question": prompt,
                    "chat_history": st.session_state.chat_history
                })

                st.markdown(answer)

                st.session_state.chat_history.append(HumanMessage(content=prompt))
                st.session_state.chat_history.append(AIMessage(content=answer))

                if show_sources and sources:
                    with st.expander(f"📂 {len(sources)} similar incidents retrieved"):
                        for i, src in enumerate(sources, 1):
                            meta = src.metadata
                            st.markdown(f"""
**{i}. {meta.get('incident_id', 'N/A')}** — {meta.get('fund', '')}
🔴 Severity: `{meta.get('severity', '')}` · Issue: `{meta.get('issue_type', '')}` · Feed: `{meta.get('feed_source', '')}` · ⏱ {meta.get('resolution_time_mins', '')} mins
""")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                err = f"⚠️ Error: {str(e)}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})