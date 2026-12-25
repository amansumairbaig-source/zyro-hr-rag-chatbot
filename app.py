import os
import re

import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Zyro Dynamics | HR Help Desk",
    page_icon="💬",
    layout="wide",
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-120b"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


# --------------------------------------------------
# MODEL
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


# --------------------------------------------------
# PDF EXTRACTION AND CHUNKING
# --------------------------------------------------

def extract_pdf_text(uploaded_files):
    documents = []

    for uploaded_file in uploaded_files:
        try:
            reader = PdfReader(uploaded_file)
            page_text = [
                page.extract_text() or ""
                for page in reader.pages
            ]
            text = "\n".join(page_text).strip()

            if text:
                documents.append({
                    "filename": uploaded_file.name,
                    "text": text,
                })
            else:
                st.warning(f"No readable text found in {uploaded_file.name}.")

        except Exception as exc:
            st.error(f"Could not read {uploaded_file.name}: {exc}")

    return documents


def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    start = 0
    step = chunk_size - overlap

    while start < len(words):
        chunk = " ".join(words[start:start + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
        start += step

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


# --------------------------------------------------
# QUESTION-AWARE POLICY FILTERING
# --------------------------------------------------

def get_preferred_sources(question):
    q = question.lower()

    posh_terms = [
        "sexual harassment",
        "posh",
        "icc",
        "harassment complaint",
        "harassment inquiry",
        "harassment investigation",
        "workplace harassment",
        "complaint against harassment",
    ]

    if any(term in q for term in posh_terms):
        return ["08_Prevention_of_Sexual_Harassment_Policy.pdf"]

    misconduct_terms = [
        "misconduct",
        "gross or wilful",
        "gross or willful",
        "gross misconduct",
        "wilful misconduct",
        "willful misconduct",
        "serious misconduct",
        "code of conduct",
        "conduct violation",
        "disciplinary action",
        "disciplinary measures",
        "disciplinary consequences",
    ]

    if any(term in q for term in misconduct_terms):
        return [
            "04_Code_of_Conduct.pdf",
            "09_Onboarding_and_Separation_Policy.pdf",
        ]

    return None


# --------------------------------------------------
# SEMANTIC RETRIEVAL
# --------------------------------------------------

def retrieve(question, chunks, vectors, embedding_model, top_k=5):
    if not chunks or vectors is None:
        return []

    preferred_sources = get_preferred_sources(question)
    print("DEBUG preferred_sources:", preferred_sources)

    if preferred_sources:
        eligible_indices = [
            index
            for index, chunk in enumerate(chunks)
            if chunk["source"] in preferred_sources
        ]
    else:
        eligible_indices = list(range(len(chunks)))

    print("DEBUG eligible chunks:", len(eligible_indices))

    # Do not fall back to unrelated documents if a required policy is absent.
    if not eligible_indices:
        print("DEBUG: No eligible policy chunks found.")
        return []

    query_vector = embedding_model.encode(
        [question],
        convert_to_numpy=True,
    )

    eligible_vectors = vectors[eligible_indices]
    scores = cosine_similarity(query_vector, eligible_vectors)[0]
    ranked_positions = np.argsort(scores)[::-1][:top_k]

    results = []

    for position in ranked_positions:
        original_index = eligible_indices[position]
        result = chunks[original_index].copy()
        result["score"] = float(scores[position])
        results.append(result)

    print(
        "DEBUG retrieved sources:",
        sorted({item["source"] for item in results}),
    )

    return results


# --------------------------------------------------
# OUT-OF-SCOPE DETECTION
# --------------------------------------------------

def is_out_of_scope(question):
    q = question.lower()

    unrelated_terms = [
        "bitcoin",
        "cryptocurrency",
        "crypto price",
        "stock market",
        "weather",
        "zoho",
        "salesforce",
        "football score",
        "cricket score",
    ]

    return any(term in q for term in unrelated_terms)


# --------------------------------------------------
# GROQ ANSWER GENERATION
# --------------------------------------------------

def generate_answer(question, chunks, vectors, embedding_model, api_key):
    if is_out_of_scope(question):
        return (
            "I can only answer questions related to Zyro Dynamics HR policies. "
            "Please ask an HR-related question."
        ), []

    results = retrieve(
        question,
        chunks,
        vectors,
        embedding_model,
        top_k=5,
    )

    if not results:
        return (
            "I could not find relevant information in the available HR policy "
            "documents. Please contact HR for clarification."
        ), []

    context = "\n\n---\n\n".join(
        (
            f"SOURCE: {item['source']}\n"
            f"RELEVANCE: {item['score']:.3f}\n"
            f"POLICY PASSAGE:\n{item['text']}"
        )
        for item in results
    )

    preferred_sources = get_preferred_sources(question)
    extra_rules = ""

    if preferred_sources == [
        "04_Code_of_Conduct.pdf",
        "09_Onboarding_and_Separation_Policy.pdf",
    ]:
        extra_rules = """
GENERAL MISCONDUCT RULES:
- This is a general misconduct question, not a POSH-specific question.
- Use only the Code of Conduct and Separation Policy passages supplied.
- Do not use or invent sanctions from the Sexual Harassment Prevention Policy.
- The Code of Conduct does not provide a complete list of general disciplinary penalties.
- The Separation Policy identifies gross or wilful misconduct as a possible ground
  for involuntary separation; do not describe termination as automatic.
- IMPORTANT: The no-payment-in-lieu-of-notice clause specifically refers to
  termination on grounds of wilful misconduct or unethical conduct. Do not
  automatically extend that notice-pay rule to every gross-misconduct case.
- Do not invent warnings, suspensions, transfers, deductions, or other penalties.
"""

    prompt = f"""
You are the HR Help Desk assistant for Zyro Dynamics Pvt. Ltd.

Answer the employee's question using ONLY the supplied policy passages.

STRICT RULES:
1. Do not invent company policies, rules, penalties, benefits, or procedures.
2. If the passages do not support an answer, say that the available policy
   documents do not specify it.
3. Keep grades, dates, thresholds, amounts, conditions, and exceptions exact.
4. Cite factual claims with the exact PDF filename.
5. Never mix rules from unrelated policies.
6. Distinguish what a policy explicitly states from what it does not specify.
7. A similarity score does not prove that a passage answers the question.

{extra_rules}

EMPLOYEE QUESTION:
{question}

POLICY CONTEXT:
{context}

Write a concise, accurate, helpful answer:
"""

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a careful HR policy assistant. "
                        "Never invent or broaden policy rules."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_completion_tokens=700,
        )

        answer = response.choices[0].message.content
        return answer.strip(), results

    except Exception as exc:
        return f"Error generating answer: {exc}", results


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "chunks" not in st.session_state:
    st.session_state["chunks"] = []

if "vectors" not in st.session_state:
    st.session_state["vectors"] = None

if "indexed_files" not in st.session_state:
    st.session_state["indexed_files"] = []

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []


# --------------------------------------------------
# USER INTERFACE
# --------------------------------------------------

st.title("💬 Zyro Dynamics HR Help Desk")
st.caption(
    "Ask questions about company HR policies. "
    "Answers are grounded in the policy PDFs you upload."
)

with st.sidebar:
    st.header("1. Load policy documents")
    st.write(
        "Upload the authorized HR policy PDFs. Documents are processed "
        "in this session and are not stored in this GitHub repository."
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
    st.write(
        "Configure your Groq key in Streamlit secrets or as "
        "the GROQ_API_KEY environment variable."
    )
    st.code('GROQ_API_KEY = "your-key-here"', language="toml")


if process_button:
    with st.spinner(
        "Extracting PDFs and creating the searchable knowledge base..."
    ):
        try:
            documents = extract_pdf_text(uploaded_files)
            if not documents:
                raise ValueError("No readable policy PDFs were uploaded.")

            embedding_model = load_embedding_model()
            chunks, vectors = build_index(documents, embedding_model)

            st.session_state["chunks"] = chunks
            st.session_state["vectors"] = vectors
            st.session_state["indexed_files"] = [
                document["filename"] for document in documents
            ]
            st.session_state["chat_history"] = []

            st.success(
                f"Processed {len(documents)} PDFs and created "
                f"{len(chunks)} text chunks."
            )

        except Exception as exc:
            st.error(f"Could not process the PDFs: {exc}")


if st.session_state["chunks"]:
    st.success(
        f"Knowledge base ready: {len(st.session_state['indexed_files'])} PDFs · "
        f"{len(st.session_state['chunks'])} chunks"
    )

    with st.expander("Loaded documents"):
        for filename in st.session_state["indexed_files"]:
            st.write(f"📄 {filename}")

    with st.expander("DEBUG - Available policy sources"):
        for filename in sorted({
            item["source"] for item in st.session_state["chunks"]
        }):
            st.write(filename)

    for message in st.session_state["chat_history"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("Retrieved policy sources"):
                    for source in message["sources"]:
                        st.markdown(
                            f"**{source['source']}** · "
                            f"relevance {source['score']:.3f}"
                        )

    question = st.chat_input("Ask an HR policy question...")

    if question:
        st.session_state["chat_history"].append({
            "role": "user",
            "content": question,
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                api_key = st.secrets.get(
                    "GROQ_API_KEY",
                    os.getenv("GROQ_API_KEY"),
                )

                if not api_key:
                    st.error(
                        "Groq API key not found. Configure GROQ_API_KEY "
                        "in Streamlit secrets or your environment."
                    )
                else:
                    with st.spinner(
                        "Searching policies and preparing an answer..."
                    ):
                        answer, sources = generate_answer(
                            question,
                            st.session_state["chunks"],
                            st.session_state["vectors"],
                            load_embedding_model(),
                            api_key,
                        )

                    st.markdown(answer)

                    if sources:
                        with st.expander("DEBUG - Retrieved Sources"):
                            for source in sources:
                                st.write(
                                    f"📄 {source['source']} | "
                                    f"Relevance: {source['score']:.3f}"
                                )

                    st.session_state["chat_history"].append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })

            except Exception as exc:
                st.error(f"Answer generation failed: {exc}")
