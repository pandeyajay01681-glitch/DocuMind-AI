
import os
import hashlib
import streamlit as st

from rag_engine import RAGEngine


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------- API CONFIG ----------------

api_key = (
    st.secrets.get("GEMINI_API_KEY", "")
    if "GEMINI_API_KEY" in st.secrets
    else os.getenv("GEMINI_API_KEY", "")
)

if not api_key:
    st.error(
        "Gemini API key is missing. Configure "
        "GEMINI_API_KEY in Streamlit secrets."
    )
    st.stop()


# ---------------- SESSION STATE ----------------

if "engine" not in st.session_state:
    try:
        st.session_state.engine = RAGEngine(api_key)
    except Exception as error:
        st.error(f"Could not initialize RAG engine: {error}")
        st.stop()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "documents" not in st.session_state:
    st.session_state.documents = []

if "uploaded_hashes" not in st.session_state:
    st.session_state.uploaded_hashes = set()


# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>

.stApp {
    background: #0b1020;
    color: #f5f7ff;
}

[data-testid="stSidebar"] {
    background: #11182b;
    border-right: 1px solid #28334b;
}

.hero {
    padding: 28px;
    border-radius: 18px;
    background: linear-gradient(120deg, #172554, #312e81);
    border: 1px solid #475569;
    margin-bottom: 24px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 5px;
}

.hero p {
    color: #dbeafe;
    font-size: 16px;
}

.metric {
    background: #151f35;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 14px;
}

div[data-testid="stChatMessage"] {
    border: 1px solid #27344e;
    border-radius: 12px;
    padding: 12px;
    background: #121a2c;
}

.stButton button {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("📚 DocuMind AI")

    st.caption("Intelligent Document Research Assistant")

    st.divider()

    st.subheader("Navigation")

    st.write("🏠 Dashboard")
    st.write("📄 Document Library")
    st.write("💬 AI Research Chat")
    st.write("📊 Document Analytics")

    st.divider()

    st.subheader("Uploaded Documents")

    if st.session_state.documents:

        for document in st.session_state.documents:
            st.write("📄 " + document["filename"])

    else:
        st.caption("No documents uploaded yet.")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    if st.button("🔄 Reset Workspace", use_container_width=True):
        st.session_state.engine = RAGEngine(api_key)
        st.session_state.chat_history = []
        st.session_state.documents = []
        st.session_state.uploaded_hashes = set()
        st.rerun()


# ---------------- MAIN HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>DocuMind AI ✨</h1>
    <p>
    Upload documents. Understand complex information.
    Get intelligent answers powered by RAG.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- DASHBOARD METRICS ----------------

total_docs = len(st.session_state.documents)

total_pages = sum(
    doc["pages"] for doc in st.session_state.documents
)

total_chunks = sum(
    doc["chunks"] for doc in st.session_state.documents
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Documents", total_docs)

with col2:
    st.metric("PDF Pages", total_pages)

with col3:
    st.metric("Indexed Chunks", total_chunks)


st.divider()


# ---------------- PDF UPLOAD ----------------

st.subheader("📂 Upload Your Research Documents")

st.write(
    "Upload PDF files to create your personal AI-powered "
    "knowledge base."
)

uploaded_files = st.file_uploader(
    "Choose PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    help="Maximum 15 MB per PDF."
)

if uploaded_files:

    for uploaded_file in uploaded_files:

        file_bytes = uploaded_file.getvalue()

        if len(file_bytes) > 15 * 1024 * 1024:
            st.warning(
                f"{uploaded_file.name} exceeds the 15 MB limit."
            )
            continue

        file_hash = hashlib.sha256(file_bytes).hexdigest()

        if file_hash in st.session_state.uploaded_hashes:
            continue

        with st.spinner(
            f"Processing {uploaded_file.name}..."
        ):

            try:
                uploaded_file.seek(0)

                result = st.session_state.engine.add_pdf(
                    uploaded_file
                )

                st.session_state.documents.append(result)

                st.session_state.uploaded_hashes.add(
                    file_hash
                )

                st.success(
                    f"Successfully indexed: {uploaded_file.name}"
                )

            except Exception as error:
                st.error(
                    f"Could not process {uploaded_file.name}: {error}"
                )


st.divider()


# ---------------- AI CHAT ----------------

st.subheader("💬 Ask Your Documents Anything")

st.caption(
    "Ask questions in natural language. "
    "The AI will retrieve relevant information from your PDFs."
)

# Display existing conversation

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("📖 View supporting sources"):

                for index, source in enumerate(
                    message["sources"], start=1
                ):

                    st.markdown(
                        f"**Source {index}:** {source['source']}"
                    )

                    st.caption(
                        f"Page {source['page']}"
                    )

                    st.write(source["text"])

                    st.divider()


# Question input

question = st.chat_input(
    "Ask a question about your uploaded PDF..."
)

if question:

    if st.session_state.engine.collection.count() == 0:

        st.warning(
            "Please upload and process a PDF before asking questions."
        )

    else:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating an answer..."
            ):

                try:

                    answer, sources = (
                        st.session_state.engine.generate_answer(
                            question,
                            st.session_state.chat_history[:-1]
                        )
                    )

                    st.markdown(answer)

                    with st.expander(
                        "📖 View supporting sources"
                    ):

                        for index, source in enumerate(
                            sources, start=1
                        ):

                            st.markdown(
                                f"**Source {index}:** "
                                f"{source['source']}"
                            )

                            st.caption(
                                f"Page {source['page']}"
                            )

                            st.write(source["text"])

                            st.divider()

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as error:

                    st.error(
                        f"Unable to generate answer: {error}"
                    )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "DocuMind AI | Built with Python, Gemini, "
    "ChromaDB and Retrieval-Augmented Generation"
)
