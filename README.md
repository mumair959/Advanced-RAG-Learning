# Advanced RAG System

A sophisticated Retrieval Augmented Generation (RAG) system built with Python, combining dense and sparse retrieval methods, intelligent reranking, and context optimization to provide accurate, grounded responses powered by local LLMs.

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Installation & Setup](#installation--setup)
- [Configuration](#configuration)
- [Usage](#usage)
- [API Endpoints](#api-endpoints)
- [RAG Pipeline](#rag-pipeline)
- [Components](#components)
- [Development](#development)
- [Performance & Optimization](#performance--optimization)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

## Overview

The Advanced RAG System is a comprehensive pipeline that enhances Large Language Model (LLM) responses by integrating real-time document retrieval. Instead of relying solely on an LLM's training data, this system retrieves relevant documents from a knowledge base, processes them intelligently, and provides them as context to the LLM, ensuring responses are grounded in actual data.

**Key Use Cases:**
- Document-based Q&A systems
- Knowledge base search
- Enterprise information retrieval
- Context-aware chatbots
- Fact-grounded response generation

## Key Features

### Retrieval Methods
- **Hybrid Search**: Combines dense (semantic) and sparse (BM25) retrieval for comprehensive coverage
- **Vector Search**: Uses FAISS for efficient similarity search on high-dimensional embeddings
- **BM25 Retrieval**: Implements keyword-based ranking for exact term matching

### Query Processing
- **Query Expansion**: Generates multiple query variants to improve retrieval coverage
- **Intelligent Reranking**: Uses cross-encoders to re-evaluate and rank retrieved documents
- **Context Compression**: Extracts the most relevant sentences from retrieved documents

### Performance & Caching
- **Redis Caching**: Caches query results to avoid redundant processing
- **Context Optimization**: Reduces context length while preserving relevance
- **Efficient Vector Search**: Leverages FAISS for fast similarity search at scale

### Local LLM Integration
- **Ollama Integration**: Uses local LLMs (default: Llama 3.2 1B) for inference
- **Temperature Control**: Optimized settings (0.1) for consistent, grounded responses
- **Customizable Prompts**: Template-based prompt engineering

### Evaluation Framework
- **Retrieval Metrics**: Recall@K and Mean Reciprocal Rank (MRR) measurements
- **Relevance Assessment**: Semantic similarity-based evaluation
- **Performance Benchmarking**: Built-in evaluation dataset and metrics

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    User Query                           │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │   Cache Check         │ ◄── Redis Cache
         └───────────┬───────────┘
                     │ (Cache Miss)
                     ▼
         ┌───────────────────────┐
         │  Query Expansion      │ ◄── Generate Query Variants
         └───────────┬───────────┘
                     │
        ┌────────────┴────────────┐
        │                         │
        ▼                         ▼
   ┌─────────────┐         ┌──────────────┐
   │Vector Search│         │BM25 Search   │
   │  (Dense)    │         │  (Sparse)    │
   └─────────────┘         └──────────────┘
        │                         │
        └────────────┬────────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  Hybrid Ranking       │ ◄── Combine Scores
         └───────────┬───────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  Deduplication        │
         └───────────┬───────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  Cross-Encoder        │ ◄── Semantic Reranking
         │  Reranking            │
         └───────────┬───────────┘
                     │
                     ▼
    ┌────────────────────────────┐
    │ Context Compression        │ ◄── Extract Relevant Sentences
    │ (Top-5 Documents)          │
    └────────────┬───────────────┘
                 │
                 ▼
    ┌────────────────────────────┐
    │ Prompt Building            │
    └────────────┬───────────────┘
                 │
                 ▼
    ┌────────────────────────────┐
    │ LLM Generation             │ ◄── Ollama (Llama 3.2)
    │ (Temperature: 0.1)         │
    └────────────┬───────────────┘
                 │
                 ▼
    ┌────────────────────────────┐
    │ Cache Storage              │ ◄── Redis (TTL: 1 hour)
    └────────────┬───────────────┘
                 │
                 ▼
         ┌───────────────────────┐
         │   Final Answer        │
         └───────────────────────┘
```

## Project Structure

```
advance_rag_system/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── faiss.index                        # FAISS vector index (binary)
├── docs.pkl                           # Serialized document store (pickle)
│
├── app/                               # Main application package
│   ├── __init__.py
│   ├── main.py                        # FastAPI application setup
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py                  # API endpoints
│   │
│   ├── cache/
│   │   ├── __init__.py
│   │   └── redis_client.py            # Redis caching implementation
│   │
│   ├── core/                          # Core utilities (if applicable)
│   │
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── llm_client.py              # Ollama LLM client
│   │   ├── prompt_template.py         # Prompt engineering templates
│   │
│   ├── rerankers/
│   │   ├── __init__.py
│   │   └── cross_encoder.py           # Cross-encoder reranking
│   │
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── vector_store.py            # FAISS-based vector store
│   │   ├── bm25.py                    # BM25 sparse retrieval
│   │   ├── hybrid.py                  # Hybrid search combining dense/sparse
│   │   └── query_expander.py          # Query expansion logic
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   ├── rag_pipeline.py            # Main RAG orchestration pipeline
│   │   └── context_compressor.py      # Context optimization
│   │
│   ├── utils/
│   │   ├── __init__.py
│   │   └── text_processing.py         # Text utilities
│   │
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py                 # Evaluation metrics (Recall@K, MRR)
│       ├── run_eval.py                # Evaluation runner
│       └── dataset.json               # Evaluation dataset
│
├── scripts/
│   └── ingest.py                      # Document ingestion script
│
├── data/                              # Data directory (documents, etc.)
│
├── tests/                             # Test suite (if available)
│
└── myenv/                             # Python virtual environment
```

## Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Framework** | FastAPI 0.136.1 | REST API server |
| **Vector DB** | FAISS 1.13.2 | Efficient similarity search |
| **Sparse Retrieval** | rank-bm25 | Keyword-based ranking |
| **Embeddings** | sentence-transformers | Dense text representation |
| **Reranking** | sentence-transformers (cross-encoder) | Semantic reranking |
| **LLM Runtime** | Ollama | Local model inference |
| **Caching** | Redis | Response caching |
| **ML/ML** | scikit-learn | ML utilities |
| **Server** | Uvicorn | ASGI server |
| **Config** | python-dotenv | Environment management |

## Installation & Setup

### Prerequisites
- Python 3.8+
- Redis Server (running on localhost:6379)
- Ollama with Llama 3.2 1B model installed

### Step 1: Clone & Navigate
```bash
git clone <repository-url>
cd advance_rag_system
```

### Step 2: Create Virtual Environment
```bash
python -m venv myenv
source myenv/Scripts/activate  # On Windows
# or
source myenv/bin/activate  # On Linux/Mac
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Verify Setup
```bash
# Check Python version
python --version

# Check installed packages
pip list | grep -E "fastapi|faiss|redis|ollama"
```

## Configuration

### Environment Variables
Create a `.env` file in the project root:

```env
# Redis Configuration
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0

# LLM Configuration
LLM_MODEL=llama3.2:1b
LLM_TEMPERATURE=0.1

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000

# Document Store
FAISS_INDEX_PATH=faiss.index
DOCS_PICKLE_PATH=docs.pkl
```

### Document Ingestion
The system comes with sample documents in [scripts/ingest.py](scripts/ingest.py). To ingest documents:

```bash
python scripts/ingest.py
```

This will:
1. Create embeddings for each document
2. Build FAISS index
3. Save documents to pickle file

## Usage

### Start the API Server
```bash
cd c:\wamp64\www\advance_rag_system
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The server will be available at: `http://localhost:8000`

### Using the API

#### Query Endpoint
**POST** `/query`

Request:
```json
{
  "query": "What is FastAPI?"
}
```

Response:
```json
{
  "response": "FastAPI is a modern web framework for building APIs with Python. It provides high performance, automatic API documentation, and uses Python type hints for request validation..."
}
```

### Python Integration
```python
from app.services.rag_pipeline import rag_pipeline
import asyncio

async def main():
    query = "What is FAISS?"
    response = await rag_pipeline(query)
    print(response)

asyncio.run(main())
```

## API Endpoints

| Endpoint | Method | Description | Payload |
|----------|--------|-------------|---------|
| `/query` | POST | Submit a question and get RAG response | `{"query": "string"}` |

### Response Format
```json
{
  "response": "The generated answer grounded in retrieved documents"
}
```

### Error Handling
- `400 Bad Request`: Missing or invalid query parameter
- `500 Internal Server Error`: LLM or retrieval error
- Response includes error message and appropriate HTTP status code

## RAG Pipeline

The RAG pipeline executes the following 9-step process:

### Step-by-Step Execution

1. **Cache Check**
   - Query is hashed and checked in Redis
   - If cached result exists and not expired, return immediately
   - Reduces latency for repeated queries

2. **Query Expansion**
   - Original query is expanded into multiple variants
   - Example: "What is FAISS?" → ["FAISS", "FAISS meaning", "FAISS explanation", "FAISS system"]
   - Improves recall by covering different query formulations

3. **Hybrid Retrieval** (for each expanded query)
   - **Dense Retrieval**: Uses FAISS to find semantically similar documents
   - **Sparse Retrieval**: Uses BM25 to find keyword-matched documents
   - Top 20 documents retrieved from each method

4. **Deduplication**
   - Removes duplicate documents from combined results
   - Preserves document order by first occurrence

5. **Cross-Encoder Reranking**
   - Uses sentence-transformers cross-encoder model
   - Re-evaluates all documents in context of the original query
   - Produces refined ranking based on semantic relevance

6. **Context Compression** (Top-5 documents)
   - Splits each document into sentences
   - Extracts sentences most similar to the query
   - Filters by relevance threshold (0.5)
   - Returns top-3 most relevant sentences

7. **Prompt Building**
   - Constructs prompt combining query, context, and instructions
   - Ensures LLM generates grounded responses

8. **LLM Generation**
   - Sends prompt to Ollama with Llama 3.2 1B model
   - Temperature set to 0.1 for consistency and grounding
   - Generates response conditioned on retrieved context

9. **Cache Storage**
   - Final answer stored in Redis with 1-hour TTL
   - Enables quick response for repeated queries

## Components

### Vector Store (`app/retrieval/vector_store.py`)
- **Model**: all-MiniLM-L6-v2 (384-dim embeddings)
- **Index**: FAISS IndexFlatL2
- **Operations**: Add documents, semantic search
- **Persistence**: Saves index and documents to disk

```python
# Usage
store = VectorStore()
store.add_documents(["Document 1", "Document 2"])
results = store.search("query", top_k=10)
```

### BM25 Retriever (`app/retrieval/bm25.py`)
- **Algorithm**: BM25Okapi variant
- **Operations**: Keyword-based ranking
- **Best for**: Exact term matching

```python
# Usage
bm25 = BM25Retriever(documents)
results = bm25.search("query", top_k=10)
```

### Hybrid Search (`app/retrieval/hybrid.py`)
- Combines dense and sparse retrieval
- Merges scores using rank-based combination
- Returns unified ranked list

```python
# Usage
results = hybrid_search(query, vector_store, bm25, top_k=20)
```

### Cross-Encoder Reranker (`app/rerankers/cross_encoder.py`)
- **Model**: cross-encoder/ms-marco-MiniLM-L-6-v2
- **Input**: Query-document pairs
- **Output**: Relevance scores

```python
# Usage
reranker = CrossEncoderReranker()
ranked_docs = reranker.rerank(query, documents)
```

### Context Compressor (`app/services/context_compressor.py`)
- Extracts relevant sentences from documents
- Uses semantic similarity to query
- Reduces context length while preserving relevance

```python
# Usage
compressor = ContextCompressor()
compressed = compressor.compress(query, documents, top_k=3)
```

### Query Expander (`app/retrieval/query_expander.py`)
- Generates query variants
- Heuristic-based expansion (e.g., "What is X?" → multiple formulations)
- Improves retrieval coverage

```python
# Usage
expander = QueryExpander()
expanded = expander.expand("What is FAISS?")
```

### LLM Client (`app/llm/llm_client.py`)
- Integrates with Ollama
- Uses Llama 3.2 1B model
- Temperature: 0.1 (for grounded responses)

```python
# Usage
llm = LLMClient()
response = llm.generate(prompt)
```

### Redis Cache (`app/cache/redis_client.py`)
- Stores query results with TTL
- Reduces redundant computation
- Key format: `prefix:query_lowercase`

```python
# Usage
cache = RedisClient()
cache.set("key", value, ex=3600)  # 1 hour TTL
cached = cache.get("key")
```

## Evaluation

The system includes evaluation metrics in `app/evaluation/metrics.py`:

### Metrics
- **Recall@K**: Proportion of relevant docs in top-K results
- **Mean Reciprocal Rank (MRR)**: Average rank of first relevant document

### Usage
```python
from app.evaluation.metrics import mean_recall_at_k, mean_reciprocal_rank

# Load evaluation dataset
results = [
    {"retrieved": [doc1, doc2, doc3], "relevant": [doc1, doc3]},
    # ... more results
]

recall = mean_recall_at_k(results, k=5)
mrr = mean_reciprocal_rank(results)
```

### Evaluation Dataset
Located at `app/evaluation/dataset.json` - contains query, retrieved docs, and relevant docs for evaluation.

## Development

### Running the Application

#### Development Server
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

#### Ingesting Documents
```bash
python scripts/ingest.py
```

#### Evaluation
```bash
python app/evaluation/run_eval.py
```

### Testing Queries

Use curl or any HTTP client:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is RAG?"}'
```

### Code Structure Best Practices

- Each module has a single responsibility
- Vector operations use numpy for efficiency
- Caching is transparent to pipeline logic
- LLM interaction is abstracted into LLMClient
- Text processing utilities in `utils/`

## Performance & Optimization

### Optimization Techniques

1. **Caching Strategy**
   - Redis cache hit prevents redundant pipeline execution
   - ~1ms cache lookup vs ~500ms full pipeline
   - 1-hour TTL balances freshness and performance

2. **Context Compression**
   - Reduces input tokens to LLM
   - Extracts only relevant sentences
   - Improves inference speed and reduces costs

3. **Hybrid Retrieval**
   - Dense search captures semantic similarity
   - Sparse search captures exact matches
   - Combined approach improves recall

4. **Reranking**
   - More accurate ranking than initial retrieval
   - Cross-encoders outperform bi-encoders for ranking
   - Applied only to top candidates (not entire index)

### Scaling Considerations

| Scale | Consideration | Solution |
|-------|---------------|----------|
| Many Documents | Index size grows | Sharding across FAISS instances |
| High QPS | Latency issues | Load balancing, query batching |
| Real-time Updates | Stale docs | Incremental index updates |
| Multiple Models | Memory | Model quantization, distillation |

## Troubleshooting

### Issue: Redis Connection Error
```
Error: ConnectionError: [Errno 10061] No connection could be made
```
**Solution**: Ensure Redis is running
```bash
# Start Redis (on Windows with WSL)
redis-server
# or use Docker
docker run -d -p 6379:6379 redis:latest
```

### Issue: Ollama Model Not Found
```
Error: Model not found: llama3.2:1b
```
**Solution**: Download the model
```bash
ollama pull llama3.2:1b
```

### Issue: FAISS Index Not Found
```
Error: FileNotFoundError: faiss.index
```
**Solution**: Ingest documents first
```bash
python scripts/ingest.py
```

### Issue: Out of Memory with Large Documents
**Solution**: 
- Process documents in batches
- Use smaller embedding models
- Enable context compression

### Issue: Slow Retrieval
**Solution**:
- Check Redis cache effectiveness
- Profile FAISS search time
- Consider index optimization (GPU acceleration)
- Reduce top_k parameter if acceptable for use case

## Metrics to Monitor

In production, track:
- **Cache Hit Rate**: Should be > 30% for repeated queries
- **Pipeline Latency**: Target < 1s for cache misses
- **Token Usage**: Monitor LLM token costs
- **Retrieval Quality**: Recall@5 and MRR metrics
- **Error Rate**: Failed queries, timeout errors

### Future Work
- [ ] Add support for more LLM providers (OpenAI, Anthropic)
- [ ] GPU acceleration for embedding generation
- [ ] Multi-language support
- [ ] Advanced query expansion techniques
- [ ] Document chunking strategies
- [ ] Web UI for testing
- [ ] Docker containerization
- [ ] Production deployment guides

## Resources

### Related Concepts
- [FAISS: Efficient Similarity Search](https://github.com/facebookresearch/faiss)
- [BM25 Algorithm](https://en.wikipedia.org/wiki/Okapi_BM25)
- [Sentence-Transformers](https://www.sbert.net/)
- [Ollama - Local LLMs](https://ollama.ai/)

### Documentation
- [FastAPI Docs](https://fastapi.tiangolo.com/)
- [Pydantic Validation](https://docs.pydantic.dev/)
- [FAISS Documentation](https://github.com/facebookresearch/faiss/wiki)
- [Redis Documentation](https://redis.io/documentation)

### Models Used
- **Embeddings**: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- **Reranking**: [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)
- **LLM**: [Llama 3.2 1B](https://ollama.ai/)

---

