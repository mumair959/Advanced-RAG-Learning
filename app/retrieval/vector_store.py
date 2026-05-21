import faiss
import numpy as np
import pickle
import os
from sentence_transformers import SentenceTransformer

class VectorStore:
    def __init__(self, index_path="faiss.index", doc_path="docs.pkl"):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index_path = index_path
        self.doc_path = doc_path

        if os.path.exists(index_path) and os.path.exists(doc_path):
            self.index = faiss.read_index(index_path)
            with open(doc_path, "rb") as f:
                self.documents = pickle.load(f)
        else:
            self.index = faiss.IndexFlatL2(384)
            self.documents = []

    def add_documents(self, docs):
        embeddings = self.model.encode(docs)
        self.index.add(np.array(embeddings))
        self.documents.extend(docs)

        # Save to disk
        faiss.write_index(self.index, self.index_path)
        with open(self.doc_path, "wb") as f:
            pickle.dump(self.documents, f)

    def search(self, query, top_k=10):
        if len(self.documents) == 0:
            return []

        query_vec = self.model.encode([query])
        distances, indices = self.index.search(np.array(query_vec), top_k)

        results = []
        for i in indices[0]:
            if 0 <= i < len(self.documents):
                results.append(self.documents[i])

        return results