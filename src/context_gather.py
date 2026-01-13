from langchain_tavily import TavilySearch

def gather_context(state):
    print("🔍 Gathering context...")

    checkpoint = state["checkpoint"]
    topic = checkpoint["topic"]
    objectives = checkpoint.get("objectives", [])

    # 1️⃣ User notes first (highest priority)
    user_notes = state.get("user_notes", "")
    if user_notes and len(user_notes.strip()) > 50:
        print("✅ Using user notes")
        state["context"] = user_notes
        state["context_source"] = "user_notes"
        return state

    # 2️⃣ Web search fallback (objective-aware)
    print("🌐 Using Tavily web search")

    search = TavilySearch(k=3)

    # 🔑 IMPROVED QUERY (THIS IS THE NEW PART)
    if objectives:
        objectives_text = ", ".join(objectives)
        query = f"{topic}. Learning objectives: {objectives_text}"
    else:
        query = f"{topic} data structure explanation and complexity"

    results = search.invoke(query)

    texts = []
    if isinstance(results, dict) and "results" in results:
        for r in results["results"]:
            if "content" in r:
                texts.append(r["content"])
            elif "snippet" in r:
                texts.append(r["snippet"])

    state["context"] = "\n".join(texts)
    state["context_source"] = "web_search"

    return state
