# Zyro Dynamics HR Help Desk — Intelligent RAG

An HR policy question-answering application built with Retrieval-Augmented Generation (RAG). It extracts text from uploaded PDF policies, splits the text into overlapping chunks, creates semantic embeddings, retrieves relevant passages, and uses Groq to generate grounded answers with source filenames.

## Features

- Upload multiple HR policy PDFs through the Streamlit interface.
- Extract PDF text with PyPDF.
- Split documents into overlapping chunks.
- Create embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Retrieve semantically relevant passages using cosine similarity.
- Generate grounded responses using the Groq API.
- Display retrieved source filenames and passage previews.
- Refuse clearly unrelated questions and acknowledge when policy evidence is insufficient.

## Architecture

```text
HR policy PDFs
     |
     v
PDF text extraction (pypdf)
     |
     v
Text chunking (900 characters, 150 overlap)
     |
     v
Sentence Transformer embeddings
     |
     v
Cosine-similarity retrieval (top 5)
     |
     v
Groq LLM with policy-only prompt
     |
     v
Answer with source citations
```

## Run locally

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Set your Groq API key as an environment variable.

   **Windows PowerShell**
   ```powershell
   $env:GROQ_API_KEY="your-groq-api-key"
   ```

   **macOS/Linux**
   ```bash
   export GROQ_API_KEY="your-groq-api-key"
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

6. Upload the authorized HR policy PDFs in the sidebar and select **Process policy documents**.

## Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and create an app from this repository.
2. Set the main file path to `app.py`.
3. In the deployed app's **Settings → Secrets**, add:

   ```toml
   GROQ_API_KEY = "your-groq-api-key"
   ```

4. Deploy the app, then upload the authorized PDFs through the sidebar.

## Security and data handling

- Never commit API keys, `.env` files, Streamlit secrets, or private policy PDFs.
- The repository intentionally does not contain the challenge's internal-use policy documents.
- Only upload policy documents you are authorized to process.
- The vector index is held in Streamlit session state; it is not persisted as a hosted database.
- Do not enter real employee personal, payroll, medical, or other confidential information into a public demo.

## Important limitations

- The application uses an in-memory index and rebuilds it when documents are processed in a session.
- Similarity retrieval is not proof that a passage answers the question; verify answers against the cited policy text.
- The unrelated-question guard is a lightweight rule-based safeguard, not a complete scope classifier.
- The model may make mistakes. Verify important HR decisions against the official policy and HR team.

## Technology stack

Python · Streamlit · Sentence Transformers · scikit-learn · PyPDF · Groq API

## Project status

The Kaggle notebook prototype completed PDF extraction, chunking, embeddings, semantic retrieval, answer generation, and creation/structural validation of a 20-row answer CSV. This repository contains the Streamlit application implementation. Deployment and live app testing are the next steps.
