import streamlit as st
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from openai import OpenAI


# ---------------- Vector DB ----------------
@st.cache_resource
def load_db():
    embeddings = SentenceTransformerEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    db = Chroma(
        persist_directory="db",
        embedding_function=embeddings
    )
    return db


def retrieve_context(query, k=8):
    db = load_db()
    results = db.similarity_search_with_score(query, k=k)
    return results


# ---------------- Local LLM ----------------
client = OpenAI(
    base_url="http://192.168.0.245:8520/v1",
    api_key="tensorrt_llm",
)


# ---------------- Streamlit App ----------------
def main():
    st.title("📄 Context-Based RAG Chatbot")

    st.markdown(
        """
        - Uses **Chroma Vector DB**
        - Answers **ONLY from retrieved context**
        - Says **I don't know** if answer not found
        """
    )

    query = st.text_input("Ask a question:")

    if query:
        with st.spinner("Retrieving context..."):
            results = retrieve_context(query)

        # Extract context
        context_chunks = [doc.page_content for doc, _ in results]
        context = "\n\n".join(context_chunks)

        # Prompt
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a factual assistant. "
                    "Answer ONLY using the provided context. "
                    "If the answer is not present, say: 'I don't know.'"
                )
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

        with st.spinner("Generating answer..."):
            response = client.chat.completions.create(
                model="/models/Qwen2.5-VL-3B-Instruct",
                messages=messages,
                max_tokens=128,
                temperature=0
            )

        answer = response.choices[0].message.content

        # ---------------- Output ----------------
        st.subheader("✅ Answer")
        st.write(answer)

        with st.expander("📚 Retrieved Context"):
            for i, (doc, score) in enumerate(results, start=1):
                st.markdown(f"**Chunk {i} (score: {score:.4f})**")
                st.write(doc.page_content)


if __name__ == "__main__":
    main()
