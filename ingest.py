"""
ingest.py - Load NAV incident data into ChromaDB vector store
Run this once before launching the app: python ingest.py
"""

import os
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

load_dotenv()

def load_incidents(csv_path: str) -> list[Document]:
    """Convert CSV rows into LangChain Document objects."""
    df = pd.read_csv(csv_path)
    documents = []

    for _, row in df.iterrows():
        # Build rich text content for each incident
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

        doc = Document(
            page_content=content,
            metadata={
                "incident_id": row['incident_id'],
                "fund": row['fund_name'],
                "feed_source": row['feed_source'],
                "issue_type": row['issue_type'],
                "severity": row['severity'],
                "resolution_time_mins": int(row['resolution_time_mins'])
            }
        )
        documents.append(doc)

    return documents


def build_vector_store(documents: list[Document], persist_dir: str = "./chroma_db"):
    """Embed documents and persist to ChromaDB."""
    print(f"Embedding {len(documents)} incidents into ChromaDB...")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_dir
    )

    print(f"Done. Vector store saved to: {persist_dir}")
    return vectorstore


if __name__ == "__main__":
    csv_path = "./data/incidents.csv"

    if not os.path.exists(csv_path):
        print(f"ERROR: {csv_path} not found.")
        exit(1)

    documents = load_incidents(csv_path)
    print(f"Loaded {len(documents)} incidents from CSV.")

    vectorstore = build_vector_store(documents)
    print("Ingestion complete. Run: streamlit run app.py")
