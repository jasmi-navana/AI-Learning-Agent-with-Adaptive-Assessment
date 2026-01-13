# app.py
# Refactored Streamlit App – NO hardcoded questions
# Interactive mode uses LangGraph backend (same as autonomous)

import streamlit as st
from dotenv import load_dotenv
import json
from datetime import datetime

load_dotenv()

from src.main import run_learning_path, run_single_checkpoint
from src.checkpoints import CHECKPOINTS

# -------------------------
# Page Config
# -------------------------
st.set_page_config(page_title="AI Autonomous Tutor", layout="wide")

st.title("🎓 AI Autonomous Tutor")
st.markdown("Interactive learning with checkpoints, assessment & Feynman teaching")

# -------------------------
# Session State Init
# -------------------------
if "mode" not in st.session_state:
    st.session_state.mode = "Autonomous"

if "last_mode" not in st.session_state:
    st.session_state.last_mode = st.session_state.mode

if "started" not in st.session_state:
    st.session_state.started = False

if "final_state" not in st.session_state:
    st.session_state.final_state = None

if "current_checkpoint" not in st.session_state:
    st.session_state.current_checkpoint = 0

if "questions" not in st.session_state:
    st.session_state.questions = None

# -------------------------
# Sidebar
# -------------------------
st.sidebar.title("📌 Learning Path")

for idx, cp in enumerate(CHECKPOINTS):
    status = "✅" if idx < st.session_state.current_checkpoint else "⏳"
    st.sidebar.write(f"{status} {cp['topic']}")

st.sidebar.progress(
    min(st.session_state.current_checkpoint / len(CHECKPOINTS), 1.0)
)

st.sidebar.markdown("### 🔍 Debugging")
st.sidebar.markdown("[Open LangSmith](https://smith.langchain.com)")

# -------------------------
# Mode Selector
# -------------------------
st.subheader("Select Learning Mode")
st.session_state.mode = st.radio(
    "",
    ["Autonomous (Auto-run)", "Interactive (UI-based)"]
)

# Reset state when switching modes
if st.session_state.mode != st.session_state.last_mode:
    st.session_state.started = False
    st.session_state.final_state = None
    st.session_state.current_checkpoint = 0
    st.session_state.questions = None
    st.session_state.last_mode = st.session_state.mode
    st.rerun()

# =====================================================
# AUTONOMOUS MODE (UNCHANGED)
# =====================================================

if st.session_state.mode == "Autonomous (Auto-run)":

    if not st.session_state.started:
        if st.button("🚀 Start Learning"):
            st.session_state.started = True
            st.rerun()

    if st.session_state.started and st.session_state.final_state is None:
        with st.spinner("Running learning agent..."):
            st.session_state.final_state = run_learning_path()

    if st.session_state.final_state:
        st.success("Learning session completed!")
        st.header("📊 Learning Path Results")

        for result in st.session_state.final_state.get("learning_path_results", []):
            with st.expander(f"Checkpoint: {result['checkpoint']}"):
                st.write(f"**Score:** {result['score']}%")
                st.write(f"**Passed:** {'✅ Yes' if result['passed'] else '❌ No'}")

        if "feynman_explanations" in st.session_state.final_state:
            st.header("🧠 Feynman Explanations")
            for fx in st.session_state.final_state["feynman_explanations"]:
                st.markdown(f"**Question:** {fx['question']}")
                st.info(fx["explanation"])

        st.download_button(
            "📄 Download Session Report (JSON)",
            data=json.dumps(st.session_state.final_state, indent=2),
            file_name="learning_session_report.json",
            mime="application/json",
        )

# =====================================================
# INTERACTIVE MODE (NO HARDCODED QUESTIONS)
# =====================================================

if st.session_state.mode == "Interactive (UI-based)":

    st.header("📝 Interactive Learning Mode")

    # Completion check
    if st.session_state.current_checkpoint >= len(CHECKPOINTS):
        st.success("🎉 Learning path completed!")

        session_report = {
            "completed": True,
            "timestamp": datetime.now().isoformat(),
            "checkpoints_completed": st.session_state.current_checkpoint,
        }

        st.download_button(
            "📄 Download Session Summary (JSON)",
            data=json.dumps(session_report, indent=2),
            file_name="interactive_session_report.json",
        )

    else:
        cp = CHECKPOINTS[st.session_state.current_checkpoint]
        st.subheader(f"Checkpoint: {cp['topic']}")
        st.markdown("Answer the questions below:")

        # STEP 1: Get questions from LangGraph (once per checkpoint)
        if st.session_state.questions is None:
            result = run_single_checkpoint(cp)
            st.session_state.questions = result.get("questions", [])

        questions = st.session_state.questions

        if not questions:
            st.error("No questions generated by the learning agent.")
            st.stop()

        # STEP 2: Render questions
        user_answers = {}
        for i, q in enumerate(questions, 1):
            question_text = q["text"]
            user_answers[q] = st.text_input(
                f"Q{i}. {q}",
                key=f"{cp['topic']}_q{i}"
            )

        # STEP 3: Submit answers → LangGraph verification
        if st.button("Submit Answers"):
            if not all(user_answers.values()):
                st.warning("Please answer all questions before submitting.")
                st.stop()

            result = run_single_checkpoint(cp, user_answers)

            if result.get("passed"):
                st.success(f"Passed with score {result.get('score')}%")
                st.session_state.current_checkpoint += 1
                st.session_state.questions = None
                st.rerun()
            else:
                st.error(f"Score {result.get('score')}%. Feynman teaching triggered.")
                if result.get("feynman_explanation"):
                    st.info(result["feynman_explanation"])