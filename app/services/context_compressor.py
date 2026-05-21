from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from app.utils.text_processing import split_into_sentences

class ContextCompressor:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def compress(self, query, docs, top_k=1):
        sentences = []

        for doc in docs:
            sentences.extend(split_into_sentences(doc))

        if not sentences:
            return []

        query_emb = self.model.encode([query])[0]
        sent_embs = self.model.encode(sentences)

        scores = cosine_similarity([query_emb], sent_embs)[0]

        ranked = sorted(zip(sentences, scores), key=lambda x: x[1], reverse=True)

        threshold = 0.5
        filtered = [s for s, score in ranked if score >= threshold]

        return filtered[:top_k]