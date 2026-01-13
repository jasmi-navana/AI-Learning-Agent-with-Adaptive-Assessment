from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langsmith import traceable


@traceable(
    name="generate_questions",
    tags=["question_generation"]
)
def generate_questions(state):
    print("❓ Generating questions using Groq LLM...")

    checkpoint = state["checkpoint"]
    topic = checkpoint["topic"]
    objectives = checkpoint["objectives"]
    context = state["context"][:2000]

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.3
    )

    prompt = f"""
You are an expert computer science tutor.

Topic: {topic}

Learning objectives:
{chr(10).join(objectives)}

Context:
{context}

Generate exactly 4 clear assessment questions.
Focus on understanding, not definitions.
Do NOT include answers.
Number each question.
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    raw_questions = [
        line.strip()
        for line in response.content.split("\n")
        if line.strip() and line.strip()[0].isdigit()
    ]

    # 🔖 Tag each question for LangSmith tracing
    tagged_questions = []

    for idx, q in enumerate(raw_questions, start=1):
        tagged_questions.append({
            "text": q,
            "tags": {
                "checkpoint_topic": topic,
                "checkpoint_objectives": objectives,
                "question_index": idx
            }
        })

    state["questions"] = tagged_questions
    return state
