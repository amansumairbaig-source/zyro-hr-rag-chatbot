import os
from typing import List

import streamlit as st
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
st.set_page_config(page_title="Zyro Dynamics | HR Help Desk", page_icon="💬", layout="wide")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"
EXPECTED_PDF_COUNT = 11
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVAL_K = 5
FETCH_K = 20
MMR_LAMBDA = 0.5
MIN_RELEVANCE_SCORE = 0.25
LANGSMITH_PROJECT = "zyro-rag-challenge"

# Obvious non-HR topics are refused before retrieval. The relevance check below
# is an additional guardrail for unrelated questions not listed here.
OUT_OF_SCOPE_TERMS = (
    "bitcoin", "cryptocurrency", "crypto price", "stock market", "weather",
    "salesforce", "zoho", "football score", "fifa world cup", "cricket score",
    "recipe", "movie review", "capital of", "president of", "solve this equation",
)

def get_setting(name: str, default=None):
    try:
        value = st.secrets.get(name, default)
        if value:
            return value
    except Exception:
        pass
    return os.getenv(name, default)

def configure_langsmith():
    api_key = get_setting("LANGCHAIN_API_KEY")
    if api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = str(api_key)
        os.environ["LANGCHAIN_PROJECT"] = LANGSMITH_PROJECT
        endpoint = get_setting("LANGCHAIN_ENDPOINT")
        if endpoint:
            os.environ["LANGCHAIN_ENDPOINT"] = str(endpoint)
        return True
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    return False

@st.cache_resource(show_spinner="Loading the sentence-transformer embedding model...")
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

def extract_page_documents(uploaded_files: List) -> List[Document]:
    """Keep page metadata so every retrieved passage can be cited precisely."""
    documents = []
    for uploaded in uploaded_files:
        try:
            reader = PdfReader(uploaded)
            for page_index, page in enumerate(reader.pages):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    documents.append(
                        Document(
                            page_content=page_text,
                            metadata={
                                "source": uploaded.name,
                                "page": page_index + 1,
                            },
                        )
                    )
        except Exception as exc:
            raise ValueError(f"Could not read {uploaded.name}: {exc}") from exc
    if not documents:
        raise ValueError("No readable text was extracted from the uploaded PDFs.")
    return documents

def build_vector_store(page_documents: List[Document]):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(page_documents)
    if not chunks:
        raise ValueError("The uploaded PDFs did not produce any text chunks.")
    vector_store = FAISS.from_documents(chunks, load_embeddings())
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": RETRIEVAL_K,
            "fetch_k": FETCH_K,
            "lambda_mult": MMR_LAMBDA,
        },
    )
    return vector_store, retriever, chunks

def is_obviously_out_of_scope(question: str) -> bool:
    q = question.casefold()
    return any(term in q for term in OUT_OF_SCOPE_TERMS)

def format_documents(documents: List[Document]) -> str:
    blocks = []
    for doc in documents:
        source = doc.metadata.get("source", "Unknown policy")
        page = doc.metadata.get("page", "unknown")
        blocks.append(
            f"SOURCE: {source} | PAGE: {page}\n"
            f"POLICY EXCERPT:\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(blocks)

def build_rag_chain(api_key: str):
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are the HR Help Desk assistant for Zyro Dynamics Pvt. Ltd.
Answer only from the supplied HR policy excerpts.

Mandatory rules:
1. Treat the supplied excerpts as the only source of company policy truth.
2. Never invent or assume benefits, eligibility, deadlines, amounts, contacts, penalties, or procedures.
3. Preserve exact numbers, dates, grades, conditions, exceptions, and policy wording.
4. If the excerpts do not answer the question, say the available policy documents do not specify it and advise the employee to contact HR.
5. Cite every material policy claim inline using [Source: exact_filename.pdf, page N].
6. If sources conflict or are insufficient, explain the limitation instead of guessing.
7. Do not answer general knowledge or non-HR questions."""),
        ("human", "Employee question:\n{question}\n\nRetrieved policy excerpts:\n{context}\n\nWrite a concise, accurate answer with page-level citations.")
    ])
    llm = ChatGroq(
        api_key=api_key,
        model=LLM_MODEL,
        temperature=0.1,
        max_tokens=900,
    )
    # LCEL chain: RunnablePassthrough -> prompt -> ChatGroq -> string parser.
    return (
        RunnablePassthrough.assign(context=lambda x: format_documents(x["documents"]))
        | prompt
        | llm
        | StrOutputParser()
    )

def answer_question(question: str, vector_store, retriever, rag_chain):
    if is_obviously_out_of_scope(question):
        return (
            "I can help only with Zyro Dynamics HR policies. "
            "I can't answer that unrelated question. Please ask an HR-policy question."
        ), []

    # A relevance gate helps refuse unrelated questions even when their wording
    # is not in the explicit keyword list.
    scored = vector_store.similarity_search_with_relevance_scores(question, k=1)
    best_score = float(scored[0][1]) if scored else 0.0
    if not scored or best_score < MIN_RELEVANCE_SCORE:
        return (
            "I couldn't find sufficiently relevant information in the available "
            "Zyro Dynamics HR policies, so I can't answer reliably. Please contact HR."
        ), []

    retrieved_docs = retriever.invoke(question)  # FAISS MMR retrieval
    if not retrieved_docs:
        return (
            "I couldn't find relevant information in the available HR policies. "
            "Please contact HR for clarification."
        ), []

    answer = rag_chain.invoke({"question": question, "documents": retrieved_docs})
    return answer.strip(), retrieved_docs

# ------------------------------------------------------------
# SESSION STATE
# ------------------------------------------------------------
for key, default in {
    "vector_store": None,
    "retriever": None,
    "rag_chain": None,
    "indexed_files": [],
    "chunk_count": 0,
    "chat_history": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ------------------------------------------------------------
# USER INTERFACE
# ------------------------------------------------------------
st.title("💬 Zyro Dynamics HR Help Desk")
st.caption("An intelligent, policy-grounded HR assistant powered by RAG, FAISS, MMR and Groq.")

with st.sidebar:
    st.header("1. Upload HR policies")
    uploaded_files = st.file_uploader(
        "Upload all 11 HR policy PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        st.caption(f"{len(uploaded_files)} of {EXPECTED_PDF_COUNT} required PDFs selected.")
    groq_key = get_setting("GROQ_API_KEY")
    langsmith_ready = bool(get_setting("LANGCHAIN_API_KEY"))
    if not groq_key:
        st.error("GROQ_API_KEY is missing. Add it in Streamlit Settings → Secrets.")
    if not langsmith_ready:
        st.warning("LANGCHAIN_API_KEY is missing. Answers can run, but LangSmith traces will not be recorded.")
    else:
        st.success(f"LangSmith tracing configured · project: {LANGSMITH_PROJECT}")
    process = st.button(
        "Process 11 policy PDFs",
        type="primary",
        use_container_width=True,
        disabled=(not uploaded_files or len(uploaded_files) != EXPECTED_PDF_COUNT or not groq_key),
    )
    st.divider()
    st.markdown("**Retrieval configuration**")
    st.write(f"Chunk size: {CHUNK_SIZE} characters")
    st.write(f"Chunk overlap: {CHUNK_OVERLAP} characters")
    st.write(f"MMR: k={RETRIEVAL_K}, fetch_k={FETCH_K}, lambda={MMR_LAMBDA}")

if uploaded_files and len(uploaded_files) != EXPECTED_PDF_COUNT:
    st.info(f"Please select exactly {EXPECTED_PDF_COUNT} policy PDFs. You currently selected {len(uploaded_files)}.")

if process:
    with st.spinner("Extracting pages, chunking, embedding and building the FAISS index..."):
        try:
            configure_langsmith()
            page_documents = extract_page_documents(uploaded_files)
            vector_store, retriever, chunks = build_vector_store(page_documents)
            st.session_state.vector_store = vector_store
            st.session_state.retriever = retriever
            st.session_state.rag_chain = build_rag_chain(str(groq_key))
            st.session_state.indexed_files = sorted({d.metadata["source"] for d in page_documents})
            st.session_state.chunk_count = len(chunks)
            st.session_state.chat_history = []
            st.success(
                f"Successfully indexed {len(st.session_state.indexed_files)} PDFs, "
                f"{len(page_documents)} pages and {len(chunks)} chunks in FAISS."
            )
        except Exception as exc:
            st.error(f"Could not build the HR knowledge base: {exc}")

if st.session_state.vector_store is not None:
    st.success(
        f"Knowledge base ready · {len(st.session_state.indexed_files)} PDFs · "
        f"{st.session_state.chunk_count} chunks · FAISS + MMR"
    )
    with st.expander("View indexed policy documents"):
        for filename in st.session_state.indexed_files:
            st.write(f"📄 {filename}")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources used (PDF page citations)"):
                    for doc in message["sources"]:
                        st.markdown(
                            f"- **{doc.metadata.get('source', 'Unknown')}**, "
                            f"page **{doc.metadata.get('page', '?')}**"
                        )

    question = st.chat_input("Ask an HR policy question...")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                configure_langsmith()
                with st.spinner("Checking scope, retrieving policy passages with MMR and generating an answer..."):
                    answer, source_docs = answer_question(
                        question,
                        st.session_state.vector_store,
                        st.session_state.retriever,
                        st.session_state.rag_chain,
                    )
                st.markdown(answer)
                if source_docs:
                    with st.expander("Sources used (PDF page citations)"):
                        for doc in source_docs:
                            st.markdown(
                                f"- **{doc.metadata.get('source', 'Unknown')}**, "
                                f"page **{doc.metadata.get('page', '?')}**"
                            )
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": source_docs,
                })
            except Exception as exc:
                st.error(f"Answer generation failed: {exc}")

st.divider()
st.caption(
    "For demonstration only. Verify important employment decisions against the official policy "
    "and HR team. Do not enter real employee personal or confidential information."
)
