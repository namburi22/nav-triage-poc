#!/bin/bash
echo "Setting up NAV Incident Triage POC..."
pip install langchain langchain-openai langchain-community chromadb openai streamlit pandas python-dotenv tiktoken
echo "Done! Run: streamlit run app.py"
