from app.retrieval.vector_store import VectorStore
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import hybrid_search
from app.rerankers.cross_encoder import CrossEncoderReranker
from app.retrieval.query_expander import QueryExpander
from app.services.context_compressor import ContextCompressor
from app.llm.llm_client import LLMClient
from app.cache.redis_client import RedisClient
from app.llm.prompt_template import build_prompt

vector_store = VectorStore()
reranker = CrossEncoderReranker()
expander = QueryExpander()
compressor = ContextCompressor()
cache = RedisClient()
llm = LLMClient()

# initialize
documents = vector_store.documents
bm25 = BM25Retriever(documents)

async def rag_pipeline(query: str):
    cache_key = cache.build_cache_key("final_answer", query)

    # Step 1: Check cache
    cached = cache.get(cache_key)
    if cached:
        print("Cache hit")
        return cached
    
    # Step 2: Expand query
    queries = expander.expand(query)

    all_docs = []

    # Step 3: Hybrid retrieval for each query
    for q in queries:
        docs = hybrid_search(q, vector_store, bm25, top_k=20)
        all_docs.extend(docs)

    # Step 4: Deduplicate
    unique_docs = list(dict.fromkeys(all_docs))

    # Step 5: Rerank
    ranked_docs = reranker.rerank(query, unique_docs)
    print("\n--- Reranked Docs ---")
    for doc in ranked_docs:
        print(doc)

    # Step 6: Context Compression
    compressed_context = compressor.compress(query, ranked_docs[:5], top_k=3)

    # Step 7: Set Compressed context
    context = "\n".join(compressed_context)

    # Step 8: LLM call (mock for now)
    prompt = build_prompt(query, context)
    answer = llm.generate(prompt)

    # Step 9: Store in cache
    cache.set(cache_key, answer, ex=3600)

    return answer