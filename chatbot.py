from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma


def load_db():
    embeddings = SentenceTransformerEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    db = Chroma(
        persist_directory="db",   # <-- your vector DB folder
        embedding_function=embeddings
    )
    return db


def retrieve_context(query, k=4):
    db = load_db()

    results = db.similarity_search_with_score(query, k=k)

    # for idx, (doc, score) in enumerate(results, start=1):
    #     print("=" * 80)
    #     print(f"Chunk {idx}")
    #     print(f"Similarity score: {score}")
    #     print("\nContent:\n")
    #     print(doc.page_content)
    #     print("\nMetadata:\n")
    #     print(doc.metadata)
    context_list = [doc.page_content for doc, _ in results]

    # print(context_list)
    return context_list

#=============================== open api testing ===============================

# from openai import OpenAI

# client = OpenAI(
#   base_url="https://openrouter.ai/api/v1",
#   api_key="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",
# )
# history = retrieve_context(query="what is mcgonagall's role")
# instr = f"Use the following context to answer the question: {history}"
# completion = client.chat.completions.create(
#   extra_body={},
#   model="allenai/olmo-3.1-32b-instruct",
#   messages=[
#     {
#       "role": "user",
#       "content": instr
#     }
#   ]
# )
# print(completion.choices[0].message.content)


#------------------------------- local api testing ===============================
### :title OpenAI Completion Client


from openai import OpenAI

client = OpenAI(
    base_url="http://192.168.0.245:8012/v1",
    api_key="tensorrt_llm",
)
question = "what is mcgonagall's role"
history = retrieve_context(query=question)

response = client.completions.create(
    model="/models/TinyLlama-1.1B-Chat-v1.0",
    prompt=f"{history} \n  Answer the question: {question}",
    max_tokens=20,
)
print(response)

# if __name__ == "__main__":
#     query = "what is mcgonagall's role"
#     retrieve_context(query)
