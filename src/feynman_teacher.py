from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage


def feynman_teach(state):
    print("🧠 Starting Feynman Teaching Loop...")

    questions = state.get("questions", [])
    scores = state.get("per_question_scores", [])
    feedbacks = state.get("feedback", [])
    context = state.get("context", "")

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.3
    )

    weak_explanations = []

    for q, score, fb in zip(questions, scores, feedbacks):
        if score < 60:
            print(f"\n📉 Weak Question Detected (Score: {score})")
            print("Question:", q)

            prompt = f"""
You are a teacher using the Feynman technique.

Context (advanced reference material):
{context}

Question:
{q}

Why the student struggled:
{fb}

TASK:
Explain this concept in VERY SIMPLE terms.
- Assume the student is a beginner
- Avoid jargon
- Use analogies or everyday examples
- Keep sentences short
- Focus only on the core idea needed to answer the question
"""

            response = llm.invoke([HumanMessage(content=prompt)])
            explanation = response.content.strip()

            weak_explanations.append({
                "question": q,
                "score": score,
                "explanation": explanation
            })

            print("\n📘 Feynman Explanation:")
            print(explanation)

    # Store explanations
    state["feynman_explanations"] = weak_explanations

    # ✅ Increment retry counter ONCE per loop
    state["feynman_retry"] = state.get("feynman_retry", 0) + 1

    return state
