from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


texts = [
    "Python is a programming language.",
    "FAISS performs vector similarity search.",
    "LangChain is an LLM application framework."
]

vectors = embeddings.embed_documents(texts)

print("Total vectors:", len(vectors))
print("Dimensions:", len(vectors[0]))

