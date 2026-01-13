from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
import json
import re

# -------------------------
# Big-O detection regex
# -------------------------
BIG_O_PATTERN = re.compile(
    r"O\s*\(\s*[A-Za-z0-9+\-*/\s×]+\s*\)",
    re.IGNORECASE
)


def verify_answers(state):
    print("🧪 Verifying answers using Groq LLM grading...")

    questions = state["questions"]
    context = state["context"]

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.2
    )

    learner_answers = []

    print("\n✍️ Please answer the following questions:\n")
    for q in questions:
        q_text = q["text"] if isinstance(q, dict) else q
        print(q_text)
        ans = input("Your answer: ")
        learner_answers.append(ans.strip())

    scores = []
    feedbacks = []

    for q, answer in zip(questions, learner_answers):

        q_text = q["text"] if isinstance(q, dict) else q

        # --------------------------------------
        # BASIC SANITY CHECKS (very light)
        # --------------------------------------

        if not answer:
            scores.append(0)
            feedbacks.append("No answer provided.")
            continue

        # If time complexity is asked → Big-O is required
        if "time complexity" in q_text.lower():
            if not BIG_O_PATTERN.search(answer):
                scores.append(30)
                feedbacks.append("Time complexity question requires Big-O notation.")
                continue

        # --------------------------------------
        # LLM-BASED GRADING (PRIMARY JUDGE)
        # --------------------------------------

        prompt = f"""
You are a strict but fair computer science examiner.

Context:
{context}

Question:
{q_text}

Student Answer:
{answer}

GRADING RULES:
- Correct concise answer → 70–85
- Correct with explanation → 85–100
- Minor mistakes → 50–69
- Incorrect → BELOW 40
- Do NOT penalize short but correct answers
- Judge correctness relative to the context

Return ONLY valid JSON:
{{ "score": number, "feedback": "reason" }}
"""

        response = llm.invoke([HumanMessage(content=prompt)])

        try:
            result = json.loads(response.content)
            score = int(result.get("score", 0))
            feedback = result.get("feedback", "No feedback provided")
        except Exception:
            score = 0
            feedback = "LLM evaluation failed"

        score = max(0, min(score, 100))

        scores.append(score)
        feedbacks.append(feedback)

    final_score = round(sum(scores) / len(scores), 2)

    state["score"] = final_score
    state["per_question_scores"] = scores
    state["feedback"] = feedbacks

    print(f"\n📊 Final Groq-based Score: {final_score}%")
    return state
