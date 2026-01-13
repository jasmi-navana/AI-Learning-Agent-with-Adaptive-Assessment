# src/main.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

from src.graph import build_graph
from src.checkpoints import CHECKPOINTS


PASS_THRESHOLD = 70


def run_learning_path():
    learning_state = {
        "checkpoint_results": []
    }

    for idx, checkpoint in enumerate(CHECKPOINTS):
        print(f"\n🚀 Starting Checkpoint {idx + 1}: {checkpoint['topic']}")

        # Build a fresh graph per checkpoint
        graph = build_graph()

        state = {
            "checkpoint": checkpoint,
            "current_checkpoint": idx,
            "feynman_retry": 0
        }

        final_state = graph.invoke(state)

        score = final_state.get("score", 0)
        passed = score >= PASS_THRESHOLD

        result = {
            "checkpoint": checkpoint["topic"],
            "score": score,
            "passed": passed
        }

        learning_state["checkpoint_results"].append(result)

        print(f"✅ Completed {checkpoint['topic']}")
        print("Score:", score)

        if not passed:
            print("🛑 Learning path stopped (checkpoint not cleared)")
            break

    return learning_state
def run_single_checkpoint(checkpoint, user_answers=None):
    """
    Runs ONE checkpoint using LangGraph.

    If user_answers is None:
        → Generates questions only
    If user_answers is provided:
        → Verifies answers and applies Feynman logic
    """

    # Build a fresh graph (same as autonomous mode)
    graph = build_graph()

    # Build state (MATCHES your existing graph expectations)
    state = {
        "checkpoint": checkpoint,
        "user_answers": user_answers,
        "feynman_retry": 0
    }

    # Run LangGraph
    final_state = graph.invoke(state)

    return {
        "questions": final_state.get("questions", []),
        "score": final_state.get("score", 0),
        "passed": final_state.get("score", 0) >= PASS_THRESHOLD,
        "feynman_explanation": final_state.get("feynman_explanation")
    }

    


def main():
    final_results = run_learning_path()

    print("\n📊 FINAL LEARNING PATH RESULT")
    for r in final_results["checkpoint_results"]:
        print(r)


if __name__ == "__main__":
    main()
