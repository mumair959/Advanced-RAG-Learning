from app.retrieval.vector_store import VectorStore

docs = [
    "FastAPI is a modern web framework for building APIs with Python.",
    "FAISS is used for efficient similarity search.",
    "Cross-encoders improve ranking by evaluating query and document together.",
    "RAG stands for Retrieval Augmented Generation.",
    "Redis is an in-memory key-value database commonly used for caching and fast data access in production systems."
    "Redis is used for caching in production systems."
]

store = VectorStore()
store.add_documents(docs)

print("Documents indexed successfully!")