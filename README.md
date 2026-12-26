# Zyro Dynamics HR Help Desk — Intelligent RAG

A Retrieval-Augmented Generation (RAG) HR assistant for the NxtWave Intelligent RAG Challenge. The enhanced implementation loads the 11 internal HR policy PDFs, extracts page-aware text, chunks and embeds the content, indexes it in FAISS, retrieves diverse passages with MMR, and generates grounded answers through a LangChain Expression Language (LCEL) chain and Groq.

## Project links

- **Enhanced NxtWave notebook:** [nxtwave_complete_rag_solution.ipynb](nxtwave_complete_rag_solution.ipynb)
- **Original scored Kaggle notebook:** [Open the submitted notebook](https://www.kaggle.com/code/amansumairbaig/notebookfb224126e6?scriptVersionId=387999543)
- **Streamlit application:** [Open the HR Help Desk](https://zyro-hr-rag-chatbot-njhcpbvm6kjcf57vbyw6mw.streamlit.app/)
- **GitHub repository:** [View source code](https://github.com/amansumairbaig-source/zyro-hr-rag-chatbot)

> The original scored notebook and its 88.53 Kaggle result are preserved. The enhanced notebook is a separate implementation so the prior submission is not overwritten.

## Implemented challenge requirements

- Loads and validates all 11 HR policy PDFs.
- Extracts text page by page and preserves PDF filename and page number metadata.
- Splits policy text into overlapping chunks (1,000 characters; 150-character overlap).
- Creates embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Builds a FAISS vector store.
- Uses Maximal Marginal Relevance (MMR) retrieval with `k=5`, `fetch_k=20`, and `lambda_mult=0.5`.
- Uses an LCEL chain: `RunnablePassthrough → ChatPromptTemplate → ChatGroq → StrOutputParser`.
- Grounds answers in retrieved excerpts and requests inline citations in the form `[Source: filename.pdf, page N]`.
- Uses explicit out-of-scope checks plus a semantic relevance gate before generation.
- Supports LangSmith tracing under project name `zyro-rag-challenge` when `LANGCHAIN_API_KEY` is configured.
- Generates and validates a 20-row `submission.csv` with `question_id` and plain-text `answer` columns.

## Streamlit application architecture

```text
11 HR policy PDFs
      |
      v
Page-aware PDF extraction (PyPDF)
      |
      v
Recursive character chunking (1,000 / 150)
      |
      v
SentenceTransformer embeddings
      |
      v
FAISS vector store
      |
      v
MMR retriever (k=5, fetch_k=20, lambda=0.5)
      |
      v
LCEL chain (prompt -> Groq -> output parser)
      |
      v
Grounded answer + PDF filename/page citations
```

## Configure secrets

### Kaggle notebook

In Kaggle, enable Internet access for package installation and add these secrets under Notebook Settings → Add-ons → Secrets:

- `GROQ_API_KEY` — required for answer generation.
- `LANGCHAIN_API_KEY` — required for LangSmith tracing (get a key at [smith.langchain.com](https://smith.langchain.com)).

The enhanced notebook sets the LangSmith project name to `zyro-rag-challenge`.

### Streamlit Community Cloud

In the deployed app, open **App settings → Secrets** and add:

```toml
GROQ_API_KEY = "your-groq-api-key"
LANGCHAIN_API_KEY = "your-langsmith-api-key"
```

Do not commit real API keys to GitHub. If the LangSmith key is absent, the app warns that tracing is disabled; add the key to enable traces.

## Run locally

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Set `GROQ_API_KEY` and `LANGCHAIN_API_KEY` as environment variables (or configure Streamlit secrets).
5. Run:

   ```bash
   streamlit run app.py
   ```

6. Upload exactly the 11 authorized HR policy PDFs and select **Process 11 policy PDFs**.

## Retrieval and citation settings

| Setting | Value |
|---|---:|
| Embedding model | `all-MiniLM-L6-v2` |
| Chunk size | 1,000 characters |
| Chunk overlap | 150 characters |
| Vector store | FAISS |
| Retrieval strategy | MMR |
| `k` | 5 |
| `fetch_k` | 20 |
| `lambda_mult` | 0.5 |
| LangSmith project | `zyro-rag-challenge` |

Each extracted PDF page is stored as a LangChain Document with `source` and `page` metadata. The splitter carries this metadata to chunks so the answer can cite the originating PDF page.

## Submission CSV validation

The enhanced notebook checks that the output has exactly 20 rows, preserves the test question order, contains no empty answers, and has exactly these columns: `question_id`, `answer`. It writes the file to `/kaggle/working/submission.csv`.

## Security and limitations

- Never commit API keys, `.env` files, Streamlit secrets, or private policy PDFs.
- Upload only policy documents you are authorized to process.
- The FAISS index is built in memory for the current app session; it is not a persistent hosted vector database.
- The relevance threshold is a configurable guardrail and should be calibrated against the challenge's sample questions before final evaluation.
- Similarity scores do not prove that a passage answers a question. Verify important HR decisions against the official policy and HR team.
- Do not enter real employee personal, payroll, medical, or other confidential information into a public demo.

## Technology stack

Python · Streamlit · LangChain · LCEL · FAISS · MMR · Sentence Transformers · PyPDF · Groq · LangSmith
