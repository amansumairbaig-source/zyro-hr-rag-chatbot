import io
import os
import re
from typing import List, Dict

import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="Zyro Dynamics | HR Help Desk",
    page_icon="💬",
    layout="wide",
)

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-120b"


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


def extract_pdf_text(uploaded_files) -> List[Dict[str, str]]:
    documents = []
    for uploaded_file in uploaded_files:
        reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        text = "\n".join(pages).strip()
        if text:
            documents.append({"filename": uploaded_file.name, "text": text})
    return documents


def split_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def build_index(documents, embedding_model):
    chunks = []
    for document in documents:
        for chunk in split_text(document["text"]):
            chunks.append({
                "text": chunk,
                "source": document["filename"],
            })

    if not chunks:
        raise ValueError("No readable text was found in the uploaded PDFs.")

    vectors = embedding_model.encode(
        [item["text"] for item in chunks],
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return chunks, np.asarray(vectors, dtype=np.float32)


def retrieve(question: str, chunks, vectors, embedding_model, top_k: int = 5):
    query_vector = embedding_model.encode([question], convert_to_numpy=True)
    scores = cosine_similarity(query_vector, vectors)[0]
    indices = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "score": float(scores[index]),
            "text": chunks[index]["text"],
            "source": chunks[index]["source"],
        }
        for index in indices
    ]


def looks_unrelated_to_zyro_hr(question: str) -> bool:
    """A lightweight guard for clearly unrelated requests; retrieval still checks evidence."""
    q = question.lower()
    unrelated_patterns = [
        r"\bzoho\b", r"\bsalesforce\b", r"\bprime minister\b",
        r"\bweather\b", r"\bstock price\b", r"\bcrypto\b",
        r"\bcompare\b.*\b(with|to)\b",
    ]
    return any(re.search(pattern, q) for pattern in unrelated_patterns)


def generate_answer(question, chunks, vectors, embedding_model, api_key):
    if looks_unrelated_to_zyro_hr(question):
        return (
            "I can help with Zyro Dynamics HR policies and employee-related "
            "information, but this question appears to be outside that scope."
        ), []

    results = retrieve(question, chunks, vectors, embedding_model, top_k=5)
    context_parts = []
    for item in results:
        context_parts.append(
            f"SOURCE: {item['source']}\n"
            f"RELEVANCE: {item['score']:.3f}\n"
            f"PASSAGE:\n{item['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are the HR Help Desk assistant for Zyro Dynamics Pvt. Ltd.
Answer the employee's question using only the policy passages below.

Rules:
- Do not use outside knowledge or invent policy details.
- If the passages do not contain enough evidence, say that the available
  policy documents do not specify the answer.
- Do not treat a high similarity score as proof that a passage answers the question.
- Keep qualifications, grade limits, dates, thresholds and exceptions accurate.
- Never infer missing percentages, schedules, amounts or disciplinary outcomes.
- Cite each factual claim with its exact source filename, e.g. [02_Leave_Policy.pdf].
- If the question is clearly unrelated to Zyro Dynamics HR, politely refuse.

POLICY PASSAGES:
{context}

EMPLOYEE QUESTION:
{question}

Write a concise, helpful answer with source citations."""

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_completion_tokens=700,
    )
    return response.choices[0].message.content.strip(), results


st.title("💬 Zyro Dynamics HR Help Desk")
st.caption("Ask questions about company HR policies. Answers are grounded in the PDFs you upload.")

with st.sidebar:
    st.header("1. Load policy documents")
    st.write(
        "Upload the 11 authorized HR policy PDFs. Documents are processed "
        "in this session and are not committed to this GitHub repository."
    )
    uploaded_files = st.file_uploader(
        "Upload HR policy PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )
    process_button = st.button(
        "Process policy documents",
        type="primary",
        disabled=not uploaded_files,
        use_container_width=True,
    )
    st.divider()
    st.header("2. API configuration")
    st.write("Add your Groq key in Streamlit Community Cloud → App settings → Secrets.")
    st.code('GROQ_API_KEY = "your-key-here"', language="toml")

if process_button:
    with st.spinner("Extracting PDFs and creating the searchable knowledge base..."):
        try:
            docs = extract_pdf_text(uploaded_files)
            embedder = load_embedding_model()
            chunk_data, vector_data = build_index(docs, embedder)
            st.session_state["documents"] = docs
            st.session_state["chunks"] = chunk_data
            st.session_state["vectors"] = vector_data
            st.session_state["indexed_files"] = [doc["filename"] for doc in docs]
            st.session_state["chat_history"] = []
            st.success(
                f"Processed {len(docs)} PDFs and created {len(chunk_data)} text chunks."
            )
        except Exception as exc:
            st.error(f"Could not process the PDFs: {exc}")

if "chunks" not in st.session_state:
    st.info("Start by uploading your authorized HR policy PDFs in the sidebar, then click **Process policy documents**.")
else:
    st.success(
        f"Knowledge base ready: {len(st.session_state['indexed_files'])} PDFs · "
        f"{len(st.session_state['chunks'])} chunks"
    )
    with st.expander("Loaded documents"):
        for filename in st.session_state["indexed_files"]:
            st.write(f"• {filename}")

    for message in st.session_state.get("chat_history", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Retrieved policy sources"):
                    for source in message["sources"]:
                        st.markdown(
                            f"**{source['source']}** · relevance {source['score']:.3f}"
                        )
                        st.caption(source["text"][:700] + ("..." if len(source["text"]) > 700 else ""))

    question = st.chat_input("Ask an HR policy question...")
    if question:
        st.session_state["chat_history"].append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            api_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY"))
            if not api_key:
                st.error("Groq API key not found. Add GROQ_API_KEY to Streamlit secrets.")
            else:
                with st.spinner("Searching policies and preparing an answer..."):
                    try:
                        answer, sources = generate_answer(
                            question,
                            st.session_state["chunks"],
                            st.session_state["vectors"],
                            load_embedding_model(),
                            api_key,
                        )
                        st.markdown(answer)
                        if sources:
                            with st.expander("Retrieved policy sources"):
                                for source in sources:
                                    st.markdown(
                                        f"**{source['source']}** · relevance {source['score']:.3f}"
                                    )
                                    st.caption(source["text"][:700] + ("..." if len(source["text"]) > 700 else ""))
                        st.session_state["chat_history"].append(
                            {"role": "assistant", "content": answer, "sources": sources}
                        )
                    except Exception as exc:
                        st.error(f"Answer generation failed: {exc}")
