from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')

def is_relevant(doc, relevant_docs, threshold=0.7):
    doc_emb = model.encode([doc])
    rel_embs = model.encode(relevant_docs)

    scores = cosine_similarity(doc_emb, rel_embs)[0]
    return max(scores) >= threshold

def recall_at_k(retrieved_docs, relevant_docs, k):
    retrieved_k = retrieved_docs[:k]

    for doc in retrieved_k:
        if is_relevant(doc, relevant_docs):
            return 1
    return 0


def mean_recall_at_k(results, k):
    return sum(recall_at_k(r["retrieved"], r["relevant"], k) for r in results) / len(results)


def reciprocal_rank(retrieved_docs, relevant_docs):
    for i, doc in enumerate(retrieved_docs):
        if is_relevant(doc, relevant_docs):
            return 1 / (i + 1)
    return 0


def mean_reciprocal_rank(results):
    return sum(reciprocal_rank(r["retrieved"], r["relevant"]) for r in results) / len(results)