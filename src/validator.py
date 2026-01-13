# validator.py

ARRAY_KEYWORDS = [
    "array", "arrays",
    "index", "indices",
    "element", "elements",
    "contiguous", "memory",
    "access", "random access",
    "iteration", "traversal",
    "length", "size"
]

RELEVANCE_KEYWORD_THRESHOLD = 5


def validate_context(state):
    print("🧪 Validating context...")

    # 1️⃣ Get context safely
    context = state.get("context", "").lower()

    # 2️⃣ Count keyword matches
    matches = sum(
        1 for kw in ARRAY_KEYWORDS if kw in context
    )

    # 3️⃣ Compute relevance score (bounded)
    relevance_score = min(1.0, matches / RELEVANCE_KEYWORD_THRESHOLD)

    # 4️⃣ Store in state
    state["relevance_score"] = round(relevance_score, 2)

    print(f"📊 Relevance score: {state['relevance_score']}")
    return state
