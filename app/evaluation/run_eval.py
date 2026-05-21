import json
from app.services.rag_pipeline import hybrid_search, vector_store, bm25
from app.evaluation.metrics import mean_recall_at_k, mean_reciprocal_rank

def run_evaluation():
    with open("app/evaluation/dataset.json") as f:
        dataset = json.load(f)

    results = []

    for item in dataset:
        query = item["query"]
        relevant_docs = item["relevant_docs"]

        retrieved_docs = hybrid_search(query, vector_store, bm25, top_k=20)

        results.append({
            "query": query,
            "retrieved": retrieved_docs,
            "relevant": relevant_docs
        })

    recall = mean_recall_at_k(results, k=5)
    mrr = mean_reciprocal_rank(results)

    print(f"Recall@5: {recall:.2f}")
    print(f"MRR: {mrr:.2f}")

if __name__ == "__main__":
    run_evaluation()