def build_prompt(query: str, context: str):
    return f"""
You are a helpful AI assistant.

Use the provided context to answer the question as best as possible.

- If the context contains relevant information, use it to form a clear answer.
- You may rephrase or slightly expand the answer for clarity.
- If the context is completely unrelated, say:
  "I don't have enough information to answer this."

Context:
{context}

Question:
{query}

Answer:
"""