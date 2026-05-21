def hybrid_search(query, vector_store, bm25, top_k=20):
    dense_results = vector_store.search(query, top_k=top_k)
    sparse_results = bm25.search(query, top_k=top_k)

    scores = {}

    # Dense scores (assign rank-based score)
    for rank, doc in enumerate(dense_results):
        scores[doc] = scores.get(doc, 0) + (top_k - rank)

    # Sparse scores
    for rank, doc in enumerate(sparse_results):
        scores[doc] = scores.get(doc, 0) + (top_k - rank)

    # Sort by combined score
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return [doc for doc, _ in ranked]