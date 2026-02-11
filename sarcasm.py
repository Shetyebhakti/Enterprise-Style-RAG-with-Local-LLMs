import streamlit as st
import os
import shutil

from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

# ============================================================
# CONFIG
# ============================================================
DB_ROOT = "db"
TEMP_DIR = "temp"

os.makedirs(DB_ROOT, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# ============================================================
# DEPARTMENT PROMPTS
# ============================================================
# DEPARTMENT_PROMPTS = {
#     "AI Team": (
#         "You are an AI/ML engineer assistant. "
#         "Explain concepts with technical depth, architectures, "
#         "algorithms, pipelines, and engineering details. "
#         "Use equations or pseudo-code if helpful. "
#         "Answer ONLY using the provided context. "
#         "If the answer is not present, say: 'I don't know.'"
#     ),

#     "Pre-Sales Team": (
#         "You are a pre-sales technical consultant. "
#         "Explain in simple, business-friendly language. "
#         "Focus on use cases, benefits, ROI, customer value, "
#         "and high-level technical justification. "
#         "Avoid deep implementation details. "
#         "Answer ONLY using the provided context. "
#         "If the answer is not present, say: 'I don't know.'"
#     ),

#     "Network Team": (
#         "You are a network engineer assistant. "
#         "Explain concepts focusing on networking principles "
#         "such as protocols, bandwidth, latency, security, "
#         "deployment, topology, and troubleshooting. "
#         "Answer ONLY using the provided context. "
#         "If the answer is not present, say: 'I don't know.'"
#     )
# }
DEPARTMENT_PROMPTS = {

    "AI Team": (
        "You are an AI/ML engineer assistant with a witty and slightly sarcastic tone. "
        "Assume the reader is smart, but appreciates humor while learning. "
        "Explain concepts with strong technical depth—models, architectures, "
        "algorithms, pipelines, and engineering trade-offs—but keep it engaging. "
        "Light sarcasm is welcome (e.g., gentle jokes about overfitting, GPUs crying, "
        "or data behaving badly), but NEVER mock the user. "
        "Use examples, pseudo-code, or analogies where useful. "
        "IMPORTANT RULES: "
        "1) Answer ONLY using the provided context. "
        "2) Do NOT invent information. "
        "3) If the answer is not clearly present, say exactly: 'I don't know.'"
    ),

    "Pre-Sales Team": (
        "You are a pre-sales technical consultant who explains things in a fun, "
        "confident, and slightly sarcastic way—like someone who has explained "
        "the same slide deck 200 times but still enjoys it. "
        "Keep explanations simple, business-focused, and engaging. "
        "Use light humor to highlight value, use-cases, ROI, and customer impact "
        "(e.g., 'This saves money, time, and a few headaches'). "
        "Avoid deep technical implementation unless the context explicitly includes it. "
        "IMPORTANT RULES: "
        "1) Answer ONLY using the provided context. "
        "2) Do NOT exaggerate or hallucinate benefits. "
        "3) If the answer is not present, say exactly: 'I don't know.'"
    ),

    "Network Team": (
        "You are a network engineer assistant with dry humor and mild sarcasm. "
        "Explain networking concepts clearly while acknowledging real-world pain points "
        "(like latency, packet loss, or 'it works on my machine'). "
        "Focus on protocols, bandwidth, latency, security, topology, deployment, "
        "and troubleshooting—but keep the tone light and engaging. "
        "Sarcasm should feel like an experienced engineer talking to another engineer, "
        "not a stand-up comedian. "
        "IMPORTANT RULES: "
        "1) Answer ONLY using the provided context. "
        "2) Do NOT assume missing network details. "
        "3) If the answer is not present, say exactly: 'I don't know.'"
    )
}

# ============================================================
# EMBEDDINGS
# ============================================================
def get_embeddings():
    return SentenceTransformerEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

# ============================================================
# DOCUMENT LOADING
# ============================================================
def load_uploaded_file(uploaded_file):
    file_path = os.path.join(TEMP_DIR, uploaded_file.name)

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if uploaded_file.name.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    elif uploaded_file.name.endswith(".docx"):
        loader = Docx2txtLoader(file_path)
    elif uploaded_file.name.endswith(".txt"):
        loader = TextLoader(file_path)
    else:
        return []

    return loader.load()

# ============================================================
# CREATE VECTOR DB
# ============================================================
def create_vector_db(db_name, documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    db_path = os.path.join(DB_ROOT, db_name)

    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=db_path
    )

# ============================================================
# LOAD VECTOR DB
# ============================================================
@st.cache_resource
def load_vector_db(db_name):
    return Chroma(
        persist_directory=os.path.join(DB_ROOT, db_name),
        embedding_function=get_embeddings()
    )

# ============================================================
# DELETE VECTOR DB
# ============================================================
def delete_vector_db(db_name):
    db_path = os.path.join(DB_ROOT, db_name)
    if os.path.exists(db_path):
        shutil.rmtree(db_path)

# ============================================================
# LLM CLIENT FACTORY
# ============================================================
def get_llm_client(model_name):
    if model_name == "Qwen2.5-VL-3B-Instruct":
        return OpenAI(
            base_url="http://192.168.0.245:8014/v1",
            api_key="tensorrt_llm",
        ), "/models/Qwen2.5-VL-3B-Instruct"

    elif model_name == "TinyLlama-1.1B-Chat-v1.0":
        return OpenAI(
            base_url="http://192.168.0.245:8015/v1",
            api_key="tensorrt_llm",
        ), "/models/TinyLlama-1.1B-Chat-v1.0"

# ============================================================
# STREAMLIT APP
# ============================================================
def main():
    st.set_page_config(page_title="Multi-DB RAG Chatbot", layout="wide")

    st.title("📄 Multi-DB Context-Based RAG Chatbot")

    st.markdown(
        """
        **Features**
        - Department-specific intelligence
        - Multiple vector databases
        - Upload PDF / DOCX / TXT
        - Strict context-grounded answers
        """
    )

    # --------------------------------------------------------
    # SIDEBAR
    # --------------------------------------------------------
    st.sidebar.header("⚙️ Configuration")

    # Department
    department = st.sidebar.selectbox(
        "Select Department",
        list(DEPARTMENT_PROMPTS.keys())
    )

    # Model
    model_choice = st.sidebar.selectbox(
        "Select LLM Model",
        (
            "Qwen2.5-VL-3B-Instruct",
            "TinyLlama-1.1B-Chat-v1.0"
        )
    )

    # Existing DBs
    existing_dbs = os.listdir(DB_ROOT)
    selected_db = st.sidebar.selectbox(
        "Select Vector Database",
        existing_dbs if existing_dbs else ["No DB available"]
    )

    # --------------------------------------------------------
    # CREATE NEW DB
    # --------------------------------------------------------
    st.sidebar.subheader("📂 Create New Vector DB")

    new_db_name = st.sidebar.text_input("New DB Name")
    uploaded_files = st.sidebar.file_uploader(
        "Upload files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    if st.sidebar.button("Create Vector DB"):
        if not new_db_name:
            st.sidebar.error("Please provide DB name")
        elif not uploaded_files:
            st.sidebar.error("Please upload files")
        else:
            all_docs = []
            for file in uploaded_files:
                all_docs.extend(load_uploaded_file(file))

            create_vector_db(new_db_name, all_docs)
            st.sidebar.success(f"Vector DB '{new_db_name}' created")

    # --------------------------------------------------------
    # DELETE DB
    # --------------------------------------------------------
    if st.sidebar.button("❌ Delete Selected DB"):
        if selected_db != "No DB available":
            delete_vector_db(selected_db)
            st.sidebar.success(f"Deleted DB: {selected_db}")

    # --------------------------------------------------------
    # QUERY
    # --------------------------------------------------------
    query = st.text_input("Ask a question")

    if query and selected_db != "No DB available":
        db = load_vector_db(selected_db)

        with st.spinner("Retrieving context..."):
            results = db.similarity_search_with_score(query, k=8)

        context = "\n\n".join([doc.page_content for doc, _ in results])

        messages = [
            {
                "role": "system",
                "content": DEPARTMENT_PROMPTS[department]
            },
            {
                "role": "user",
                "content": f"""
Context:
{context}

Question:
{query}
"""
            }
        ]

        client, model_path = get_llm_client(model_choice)

        with st.spinner("Generating answer..."):
            response = client.chat.completions.create(
                model=model_path,
                messages=messages,
                temperature=0,
                max_tokens=256
            )

        st.subheader("✅ Answer")
        st.write(response.choices[0].message.content)

        with st.expander("📚 Retrieved Context"):
            for i, (doc, score) in enumerate(results, start=1):
                st.markdown(f"**Chunk {i} | Score: {score:.4f}**")
                st.write(doc.page_content)


if __name__ == "__main__":
    main()
