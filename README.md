# Zyro Dynamics HR Help Desk — Intelligent RAG

An HR policy question-answering project built with Retrieval-Augmented Generation (RAG). The project has a Kaggle notebook prototype and a Streamlit application. It extracts text from HR policy PDFs, splits the text into overlapping chunks, creates semantic embeddings, retrieves relevant passages, and uses Groq to generate answers grounded in the supplied policies.

## Project links

- **Kaggle notebook:** [Open the project notebook](https://www.kaggle.com/code/amansumairbaig/notebookfb224126e6?scriptVersionId=387999543)
- **Streamlit application:** [Open the HR Help Desk](https://zyro-hr-rag-chatbot-njhcpbvm6kjcf57vbyw6mw.streamlit.app/)
- **GitHub repository:** [View source code](https://github.com/amansumairbaig-source/zyro-hr-rag-chatbot)

## Features

- Upload multiple authorized HR policy PDFs through the Streamlit interface.
- Extract PDF text with PyPDF.
- Split extracted text into overlapping chunks.
- Create embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Retrieve relevant passages using cosine similarity (top 5).
- Apply question-aware source filtering for selected policy topics.
- Generate policy-grounded responses using the Groq API.
- Display retrieved source filenames and relevance scores.
- Refuse a small set of explicitly detected unrelated topics and acknowledge when no eligible policy passages are available.

## Streamlit application architecture

The Streamlit app uses the following pipeline:

```text
HR policy PDFs uploaded by the user
             |
             v
PDF text extraction (pypdf)
             |
             v
Word-based chunking (800 words, 150-word overlap)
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
Answer with source filename references
```

The Kaggle notebook is a separate prototype. Its current chunking function uses **1,200 characters with 200 characters of overlap**. Do not confuse those notebook settings with the Streamlit app's 800-word / 150-word settings.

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

1. Create an app from this GitHub repository in [Streamlit Community Cloud](https://share.streamlit.io/).
2. Set the main file path to `app.py`.
3. In the app's **Settings → Secrets**, add:

   ```toml
   GROQ_API_KEY = "your-groq-api-key"
   ```

4. Deploy the app, then upload the authorized PDFs through the sidebar.

## Security and data handling

- Never commit API keys, `.env` files, Streamlit secrets, or private policy PDFs.
- The repository does not include the challenge's internal-use policy documents.
- Only upload policy documents you are authorized to process.
- The Streamlit app keeps the searchable index in session state; it is not persisted as a hosted vector database.
- Do not enter real employee personal, payroll, medical, or other confidential information into a public demo.

## Important limitations

- The app uses an in-memory index and rebuilds it when documents are processed in a session.
- Retrieval uses cosine similarity; it does not use FAISS, ChromaDB, or MMR.
- The unrelated-question guard is a small keyword-based safeguard, not a general-purpose scope classifier.
- Source display shows filenames and relevance scores; it does not provide page-number or line-level citations.
- Similarity scores do not prove that a passage answers a question. Verify important HR decisions against the official policy and HR team.
- The model may make mistakes. Treat the app as a demonstration, not as a replacement for the official HR function.

## Technology stack

Python · Streamlit · Sentence Transformers · scikit-learn · PyPDF · Groq API

## Project status

The Kaggle notebook prototype performs PDF extraction, chunking, embeddings, cosine-similarity retrieval, Groq-based answer generation, and preparation/structural validation of the competition answer CSV. The Streamlit application provides an interactive PDF-upload and HR question-answering interface. The deployed application should be smoke-tested before presenting it as live and working.
