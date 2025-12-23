import os
import re
import uuid
import tempfile
from dotenv import load_dotenv

import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.chat_message_histories import RedisChatMessageHistory
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from sentence_transformers import CrossEncoder
import redis


# ============================================================
# ENV + STRICT REQUIREMENTS
# ============================================================

load_dotenv()

REQUIRED_VARS = [
    "GROQ_API_KEY",
    "QDRANT_URL",
    "QDRANT_API_KEY",
    "QDRANT_COLLECTION",
    "REDIS_URL",
    "PDF_PATH",
]

missing = [v for v in REQUIRED_VARS if not os.getenv(v)]
if missing:
    raise RuntimeError(f"Missing required env vars: {missing}")

PDF_PATH = os.getenv("PDF_PATH")

# ============================================================
# STREAMLIT BASICS
# ============================================================

st.set_page_config(page_title="Somali Constitution RAG", layout="wide")
st.title("📜 Somali Constitution — Qodob-Accurate RAG")

# Stable session id (Redis REQUIRED)
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# ============================================================
# PDF → PAGE-MARKED TEXT
# ============================================================

@st.cache_data(show_spinner=True)
def load_pdf_with_page_markers(pdf_path: str) -> str:
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    combined = ""
    for i, page in enumerate(pages, start=1):
        combined += f"\n[[PAGE:{i}]]\n{page.page_content}\n"
    return combined

# ============================================================
# QODOB CHUNKING (UNCHANGED LOGIC)
# ============================================================

def split_by_qodob(text: str) -> list[Document]:
    qodob_pattern = re.compile(r"(Qodobka\s+\d+aad\.)", re.IGNORECASE)
    parts = qodob_pattern.split(text)

    docs = []
    current_pages = []

    for i in range(1, len(parts), 2):
        header = parts[i].strip()
        body = parts[i + 1].strip()

        pages = re.findall(r"\[\[PAGE:(\d+)\]\]", body)
        page_nums = [int(p) for p in pages]

        page_start = min(page_nums) if page_nums else None
        page_end = max(page_nums) if page_nums else None

        clean_body = re.sub(r"\[\[PAGE:\d+\]\]", "", body).strip()

        docs.append(
            Document(
                page_content=clean_body,
                metadata={
                    "qodob": header,
                    "page_start": page_start,
                    "page_end": page_end,
                    "source": "Somali Constitution",
                },
            )
        )

    return docs

# ============================================================
# VECTOR STORE (FORCED REBUILD)
# ============================================================

@st.cache_resource(ttl=3600)
def build_vector_store():
    text = load_pdf_with_page_markers(PDF_PATH)
    docs = split_by_qodob(text)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    timeout=120.0,        # 🔑 critical
    )

# Explicitly recreate collection
    client.recreate_collection(
    collection_name=os.getenv("QDRANT_COLLECTION"),
    vectors_config=qmodels.VectorParams(
        size=384,
        distance=qmodels.Distance.COSINE,
    ),
    )

    vectorstore = QdrantVectorStore(
    client=client,
    collection_name=os.getenv("QDRANT_COLLECTION"),
    embedding=embeddings,
    )

# Controlled batch upsert (this prevents timeout)
    vectorstore.add_documents(
    docs,
    batch_size=32,        # 🔑 critical
    )

    return vectorstore, docs

    vectorstore, qodob_docs = build_vector_store()

# ============================================================
# HYBRID RETRIEVER + RERANKER
# ============================================================

    bm25 = BM25Retriever.from_documents(qodob_docs)
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 8})

    ensemble = EnsembleRetriever(
    retrievers=[bm25, vector_retriever],
    weights=[0.5, 0.5],
    )

    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def retrieve_and_rerank(query: str, ensemble, reranker, top_n: int = 5):
    docs = ensemble.invoke(query)

    pairs = [(query, d.page_content) for d in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [d for _, d in ranked[:top_n]]

# ============================================================
# REDIS CHAT HISTORY (REQUIRED)
# ============================================================

redis_client = redis.from_url(
    os.getenv("REDIS_URL"),
    decode_responses=True,
)

history = RedisChatMessageHistory(
    st.session_state.session_id,
    os.getenv("REDIS_URL"),
)

# ============================================================
# LLM + PROMPTS
# ============================================================

llm = ChatGroq(
    model="moonshotai/kimi-k2-instruct-0905",
    temperature=0.4,
    api_key=os.getenv("GROQ_API_KEY"),
)

SYSTEM_PROMPT = """
You are a legal assistant.
Answer ONLY using the provided PDF context.
If the answer is not fully supported by the context, say you cannot answer.
"""

VERIFY_PROMPT = """
Check whether the answer is fully supported by the context.
If unsupported or partially hallucinated, respond with a refusal.
"""

answer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{question}\n\nContext:\n{context}"),
    ]
)

verify_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", VERIFY_PROMPT),
        ("human", "Answer:\n{answer}\n\nContext:\n{context}"),
    ]
)




def build_retrievers(vectorstore, qodob_docs):
    bm25 = BM25Retriever.from_documents(qodob_docs)
    bm25.k = 8

    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 8})

    ensemble = EnsembleRetriever(
        retrievers=[bm25, vector_retriever],
        weights=[0.5, 0.5],
    )

    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    return ensemble, reranker

vectorstore, qodob_docs = build_vector_store()
ensemble, reranker = build_retrievers(vectorstore, qodob_docs)

# ============================================================
# CHAT LOOP
# ============================================================

for msg in history.messages:
    st.chat_message(msg.type).markdown(msg.content)

query = st.chat_input("Ask about the Somali Constitution")

if query:
    st.chat_message("user").markdown(query)
    history.add_user_message(query)

    docs = retrieve_and_rerank(query, ensemble, reranker)

    context = "\n\n".join(
        f"[{d.metadata['qodob']} | pages {d.metadata['page_start']}-{d.metadata['page_end']}]\n{d.page_content}"
        for d in docs
    )

    answer = llm.invoke(
        answer_prompt.format(question=query, context=context)
    ).content

    verified = llm.invoke(
        verify_prompt.format(answer=answer, context=context)
    ).content

    final = answer if "refuse" not in verified.lower() else "I cannot answer based on the provided document."

    st.chat_message("assistant").markdown(final)
    history.add_ai_message(final)
