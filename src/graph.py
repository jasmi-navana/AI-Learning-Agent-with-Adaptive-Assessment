from langgraph.graph import StateGraph, END

from .context_gather import gather_context
from .validator import validate_context
from .context_process import process_context
from .question_gen import generate_questions
from .verifier import verify_answers
from .feynman_teacher import feynman_teach


# -----------------------
# Configuration
# -----------------------
RELEVANCE_THRESHOLD = 0.5
PASS_THRESHOLD = 70
MAX_FEYNMAN_LOOPS = 2


# -----------------------
# Routing Logic
# -----------------------
MAX_CONTEXT_RETRIES = 3

def should_retry(state):
    retries = state.get("context_retry", 0)

    if state.get("relevance_score", 0) < RELEVANCE_THRESHOLD:
        if retries >= MAX_CONTEXT_RETRIES:
            print("🛑 Max context retries reached, proceeding anyway")
            return "process"

        state["context_retry"] = retries + 1
        return "retry"

    return "process"



def route_after_verification(state):
    """
    Decide whether learner passed or needs Feynman teaching.
    This is the ONLY place that controls looping.
    """
    score = state.get("score", 0)
    retries = state.get("feynman_retry", 0)

    if score >= PASS_THRESHOLD:
        print("✅ Checkpoint passed")
        return "end"

    if retries >= MAX_FEYNMAN_LOOPS:
        print("🛑 Max Feynman attempts reached — stopping checkpoint")
        return "end"

    print("❌ Checkpoint failed → Feynman Teaching")
    return "feynman"


# -----------------------
# Graph Definition
# -----------------------
def build_graph():
    graph = StateGraph(dict)

    # Nodes
    graph.add_node("gather_context", gather_context)
    graph.add_node("validate_context", validate_context)
    graph.add_node("process_context", process_context)
    graph.add_node("generate_questions", generate_questions)
    graph.add_node("verify_answers", verify_answers)
    graph.add_node("feynman_teach", feynman_teach)

    # Entry point
    graph.set_entry_point("gather_context")

    # Context gathering flow
    graph.add_edge("gather_context", "validate_context")

    graph.add_conditional_edges(
        "validate_context",
        should_retry,
        {
            "retry": "gather_context",
            "process": "process_context"
        }
    )

    # Assessment flow
    graph.add_edge("process_context", "generate_questions")
    graph.add_edge("generate_questions", "verify_answers")

    # Pass / Fail decision (single controller)
    graph.add_conditional_edges(
        "verify_answers",
        route_after_verification,
        {
            "end": END,
            "feynman": "feynman_teach"
        }
    )

    # ✅ Single controlled loop-back
    graph.add_edge("feynman_teach", "generate_questions")

    return graph.compile()
