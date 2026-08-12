import os
import time
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq


# ============================================================
# LOAD ENVIRONMENT
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Advanced RAG",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Advanced RAG System")
st.write("Level 1 — RAG Optimization")


# ============================================================
# API KEY CHECK
# ============================================================

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is missing in the .env file.")
    st.stop()


# ============================================================
# MODEL LIST
# ============================================================

EMBEDDING_MODELS = {
    "MiniLM": "sentence-transformers/all-MiniLM-L6-v2",
    "BGE Small": "BAAI/bge-small-en-v1.5"
}

LLM_MODELS = {
    "Llama 3.1 8B": "llama-3.1-8b-instant",
    "Llama 3.3 70B": "llama-3.3-70b-versatile"
}


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ RAG Configuration")

embedding_name = st.sidebar.selectbox(
    "Embedding Model",
    list(EMBEDDING_MODELS.keys())
)

llm_name = st.sidebar.selectbox(
    "Reasoning LLM",
    list(LLM_MODELS.keys())
)

chunk_size = st.sidebar.slider(
    "Chunk Size",
    300,
    2000,
    1000,
    100
)

chunk_overlap = st.sidebar.slider(
    "Chunk Overlap",
    0,
    500,
    100,
    50
)

top_k = st.sidebar.slider(
    "Top-K",
    1,
    10,
    5
)


# ============================================================
# SESSION STATE
# ============================================================

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "documents_loaded" not in st.session_state:
    st.session_state.documents_loaded = False


# ============================================================
# PDF UPLOAD
# ============================================================

st.subheader("📄 Upload PDF Files")

uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


# ============================================================
# PROCESS DOCUMENTS
# ============================================================

if st.button("🚀 Process Documents"):

    if not uploaded_files:
        st.warning("Please upload at least one PDF.")
        st.stop()

    all_documents = []

    start_time = time.perf_counter()

    # --------------------------------------------------------
    # LOAD PDFS
    # --------------------------------------------------------

    with st.spinner("Reading PDF files..."):

        for uploaded_file in uploaded_files:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(
                    uploaded_file.getbuffer()
                )

                temp_path = temp_file.name

            try:

                loader = PyPDFLoader(temp_path)

                documents = loader.load()

                for document in documents:

                    document.metadata["source"] = (
                        uploaded_file.name
                    )

                all_documents.extend(documents)

            finally:

                if os.path.exists(temp_path):
                    os.remove(temp_path)

    # --------------------------------------------------------
    # CHUNKING
    # --------------------------------------------------------

    with st.spinner("Creating document chunks..."):

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

        chunks = splitter.split_documents(
            all_documents
        )

    # --------------------------------------------------------
    # EMBEDDINGS
    # --------------------------------------------------------

    with st.spinner("Creating embeddings..."):

        embedding_start = time.perf_counter()

        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODELS[embedding_name],
            model_kwargs={
                "device": "cpu"
            },
            encode_kwargs={
                "normalize_embeddings": True
            }
        )

        embedding_time = (
            time.perf_counter() - embedding_start
        )

    # --------------------------------------------------------
    # CHROMA
    # --------------------------------------------------------

    with st.spinner("Creating vector database..."):

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name="advanced_rag"
        )

    st.session_state.vectorstore = vectorstore
    st.session_state.documents_loaded = True

    total_time = (
        time.perf_counter() - start_time
    )

    st.success("✅ Documents processed successfully!")

    # --------------------------------------------------------
    # STATISTICS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "PDF Files",
            len(uploaded_files)
        )

    with col2:
        st.metric(
            "Pages",
            len(all_documents)
        )

    with col3:
        st.metric(
            "Chunks",
            len(chunks)
        )

    with col4:
        st.metric(
            "Processing Time",
            f"{total_time:.2f}s"
        )

    st.write(
        f"**Embedding Model:** {embedding_name}"
    )

    st.write(
        f"**Chunk Size:** {chunk_size}"
    )

    st.write(
        f"**Chunk Overlap:** {chunk_overlap}"
    )


# ============================================================
# QUESTION ANSWERING
# ============================================================

if st.session_state.documents_loaded:

    st.divider()

    st.subheader("💬 Ask a Question")

    question = st.text_input(
        "Enter your question"
    )

    if st.button("🔍 Search"):

        if not question.strip():

            st.warning(
                "Please enter a question."
            )

            st.stop()

        # ----------------------------------------------------
        # RETRIEVAL
        # ----------------------------------------------------

        retrieval_start = time.perf_counter()

        retriever = (
            st.session_state.vectorstore
            .as_retriever(
                search_type="similarity",
                search_kwargs={
                    "k": top_k
                }
            )
        )

        retrieved_docs = retriever.invoke(
            question
        )

        retrieval_time = (
            time.perf_counter()
            - retrieval_start
        )

        # ----------------------------------------------------
        # CONTEXT
        # ----------------------------------------------------

        context = ""

        for doc in retrieved_docs:

            source = doc.metadata.get(
                "source",
                "Unknown"
            )

            page = doc.metadata.get(
                "page",
                None
            )

            if page is not None:
                page += 1

            context += f"""

SOURCE: {source}
PAGE: {page}

CONTENT:
{doc.page_content}

"""


        # ----------------------------------------------------
        # LLM
        # ----------------------------------------------------

        llm_start = time.perf_counter()

        llm = ChatGroq(
            api_key=GROQ_API_KEY,
            model=LLM_MODELS[llm_name],
            temperature=0
        )

        prompt = f"""
You are a document question-answering assistant.

Answer the question using ONLY the supplied document context.

If the answer is not present in the documents,
say:

"I could not find the answer in the uploaded documents."

Do not invent information.

Question:
{question}

Document Context:
{context}

Give a clear and concise answer.
"""

        response = llm.invoke(prompt)

        llm_time = (
            time.perf_counter() - llm_start
        )

        # ----------------------------------------------------
        # ANSWER
        # ----------------------------------------------------

        st.subheader("🤖 Answer")

        st.write(
            response.content
        )

        # ----------------------------------------------------
        # SOURCES
        # ----------------------------------------------------

        st.subheader("📚 Sources")

        shown_sources = set()

        for doc in retrieved_docs:

            source = doc.metadata.get(
                "source",
                "Unknown"
            )

            page = doc.metadata.get(
                "page",
                None
            )

            if page is not None:
                page += 1

            source_key = (
                source,
                page
            )

            if source_key not in shown_sources:

                shown_sources.add(
                    source_key
                )

                st.write(
                    f"📄 {source} — Page {page}"
                )

        # ----------------------------------------------------
        # PERFORMANCE
        # ----------------------------------------------------

        st.subheader("⏱️ Performance")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Retrieved Chunks",
                len(retrieved_docs)
            )

        with col2:
            st.metric(
                "Retrieval Time",
                f"{retrieval_time:.2f}s"
            )

        with col3:
            st.metric(
                "LLM Time",
                f"{llm_time:.2f}s"
            )