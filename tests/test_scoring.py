from src.verifier import BIG_O_PATTERN

def test_good_big_o_answer():
    answer = "The time complexity is O(W × L)"
    assert BIG_O_PATTERN.search(answer) is not None


def test_bad_answer_no_big_o():
    answer = "fast"
    assert BIG_O_PATTERN.search(answer) is None


def test_short_vague_answer():
    answer = "ok"
    assert len(answer.strip().split()) < 3


def test_valid_explanation_answer():
    answer = "Insertion takes O(L) because each character is processed once."
    assert BIG_O_PATTERN.search(answer)
    assert len(answer.split()) > 5
