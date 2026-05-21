class QueryExpander:
    def expand(self, query: str):
        expansions = [query]

        # Basic heuristic expansions
        if "what is" in query.lower():
            keyword = query.lower().replace("what is", "").strip()

            expansions.extend([
                keyword,
                f"{keyword} meaning",
                f"{keyword} explanation",
                f"{keyword} system",
            ])

        return list(set(expansions))