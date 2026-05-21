import ollama

class LLMClient:
    def generate(self, prompt: str):
        response = ollama.chat(
            model="llama3.2:1b",
            messages=[{"role": "user", "content": prompt}],
            options={
                # Lower temperature reduces randomness
                # Improves grounding and consistency
                "temperature": 0.1
            }
        )

        return response["message"]["content"]