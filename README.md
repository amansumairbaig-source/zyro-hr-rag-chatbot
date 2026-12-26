# Zyro Dynamics HR Help Desk — NxtWave Intelligent RAG Challenge

A Retrieval-Augmented Generation (RAG) HR policy assistant for Zyro Dynamics Pvt. Ltd. This repository contains the original Kaggle submission snapshot and a separate **NxtWave-compliance development branch** implementing the requested FAISS, MMR, LCEL, source-citation, guardrail, and LangSmith features.

## Project links

- **Original Kaggle notebook / submitted result:** [Open Kaggle notebook](https://www.kaggle.com/code/amansumairbaig/notebookfb224126e6?scriptVersionId=387999543)
- **Development notebook:** [nxtwave_compliant_notebook.ipynb](https://github.com/amansumairbaig-source/zyro-hr-rag-chatbot/blob/nxtwave-compliance/nxtwave_compliant_notebook.ipynb)
- **Development Streamlit app source:** [app.py on nxtwave-compliance](https://github.com/amansumairbaig-source/zyro-hr-rag-chatbot/blob/nxtwave-compliance/app.py)
- **Existing deployed app:** [Open Streamlit app](https://zyro-hr-rag-chatbot-njhcpbvm6kjcf57vbyw6mw.streamlit.app/)
- **Repository:** [GitHub](https://github.com/amansumairbaig-source/zyro-hr-rag-chatbot)

## NxtWave requirement mapping in the development branch

| Requirement | Implementation |
|---|---|
| Load all 11 HR policy PDFs | Kaggle notebook reads the competition corpus; Streamlit requires 11 uploaded PDFs |
| Chunk documents | RecursiveCharacterTextSplitter; 1,200 characters with 200 overlap |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Vector store | FAISS |
| Retrieval | MMR with k=5, fetch_k=20, lambda_mult=0.5 |
| RAG chain | LangChain Expression Language (LCEL) |
| Grounded generation | Groq ChatGroq model with policy-only prompt |
| Out-of-scope handling | Explicit topic checks plus semantic relevance gate and no-evidence refusal |
| Source citations | Original PDF filename and 1-based page number |
| Tracing | LangSmith project name: zyro-rag-challenge; guardrail decisions are traceable |
| Competition output | Validates exactly 20 rows and question_id/answer columns |

## Development architecture

```text
11 HR policy PDFs
      |
      v
Page-aware PDF extraction (pypdf / PyPDFLoader)
      |
      v
Recursive chunking (1,200 chars / 200 overlap)
      |
      v
Sentence Transformer embeddings
      |
      v
FAISS vector store
      |
      v
MMR retriever (k=5, fetch_k=20, lambda=0.5)
      |
      v
LCEL RAG chain
      |
      v
Groq LLM — grounded answer with PDF + page citation
      |
      v
Streamlit chat UI + LangSmith traces
```

## Run locally

1. Clone the repository and switch to the `nxtwave-compliance` branch.
2. Create a Python virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Set the required environment variable `GROQ_API_KEY`. For LangSmith tracing, also set `LANGCHAIN_API_KEY` and optionally `LANGCHAIN_PROJECT=zyro-rag-challenge`.
5. Run:

   ```bash
   streamlit run app.py
   ```

6. Upload exactly 11 authorized HR policy PDFs and click **Build FAISS knowledge base**.

## Streamlit Community Cloud configuration

Deploy the `nxtwave-compliance` branch with `app.py` as the main file. Add these values in **App Settings → Secrets**:

```toml
GROQ_API_KEY = "your-groq-api-key"
LANGCHAIN_API_KEY = "your-langsmith-api-key"
LANGCHAIN_PROJECT = "zyro-rag-challenge"
```

Never commit real keys or policy PDFs.

## Kaggle notebook setup

Open `nxtwave_compliant_notebook.ipynb` in Kaggle with the Intelligent RAG Challenge competition dataset attached. Enable Internet if required for installing dependencies and downloading the embedding model. Add `GROQ_API_KEY` and `LANGCHAIN_API_KEY` under Kaggle Secrets. Run the notebook from top to bottom and verify the LangSmith project before relying on trace evidence.

The notebook writes `/kaggle/working/submission.csv` and checks the required 20-row schema. This development notebook is separate from the previously submitted notebook and does not change the existing Kaggle score.

## Important validation notes

- The relevance threshold is a starting value and must be checked against the three sample questions; tune it if it rejects valid HR questions or allows unrelated questions.
- LangSmith traces are only available after a valid `LANGCHAIN_API_KEY` is configured and a traced run completes.
- Page citations depend on the PDF text extraction preserving the page metadata. Scanned image-only PDFs may require OCR.
- Do not enter real employee personal, payroll, medical, or other confidential information into a public demo.
- Verify the deployed Streamlit app after deploying this branch; a GitHub code update alone does not update an existing deployment if it tracks another branch.

## Preserved original submission

The existing Kaggle submission notebook and its prior score are intentionally kept unchanged. The new branch and `nxtwave_compliant_notebook.ipynb` are for compliance improvements and validation before any future resubmission.
