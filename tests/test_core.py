import gzip
import json
from itertools import combinations

import pytest

from src.data import choose_math_problems, load_problems, split_train_val
from src.grading import extract_answer, is_correct_gsm8k, is_correct_math
from src.passk import pass_at_k, pass_at_k_table
from src.rewards import accuracy_reward, format_reward


def test_extract_answer():
    assert extract_answer(r"The answer is \boxed{1,234}.") == 1234
    assert extract_answer(r"\boxed{\$18}") == 18
    assert extract_answer(r"\boxed{\frac{1}{2}}") == 0.5
    assert extract_answer(r"\boxed{3}, actually \boxed{-7.5}") == -7.5
    assert extract_answer("The answer is 42.") == 42
    assert extract_answer("no number here") is None


def test_math_answers():
    assert is_correct_math(r"\boxed{\dfrac{14}{3}}", r"\frac{14}{3}")
    assert is_correct_math(r"\boxed{3\sqrt{13}}", r"3\sqrt{13}")
    assert is_correct_math(r"\boxed{p-q}", "p - q")
    assert is_correct_math(r"\boxed{90}", r"90^\circ")
    assert not is_correct_math(r"\boxed{q-p}", "p - q")
    assert not is_correct_math(r"\boxed{5}", "9")


def test_pass_at_k_by_counting():
    # for small n we can check every possible choice of k answers
    n = 6
    for c in range(n + 1):
        answers = [1] * c + [0] * (n - c)
        for k in range(1, n + 1):
            choices = list(combinations(answers, k))
            solved = sum(1 for choice in choices if sum(choice) > 0)
            assert pass_at_k(n, c, k) == pytest.approx(solved / len(choices))


def test_first_baseline():
    """We must get the same results on the answers from the first experiment."""
    with open("results/baseline_hf/pass_at_k.json") as f:
        expected = json.load(f)["pass_at_k"]

    counts = []
    with gzip.open("results/baseline_hf/samples.jsonl.gz", "rt") as f:
        for line in f:
            problem = json.loads(line)
            correct = [is_correct_gsm8k(text, problem["gt"]) for text in problem["samples"]]
            assert correct == problem["correct"]
            counts.append(sum(correct))

    curve = pass_at_k_table(counts, 128).mean(axis=0)
    assert list(curve) == pytest.approx(list(expected.values()))


def test_splits():
    train, val = split_train_val(7473)
    assert len(val) == 200
    assert len(train) == 7273
    assert not set(train) & set(val)

    levels = [1] * 43 + [2] * 90 + [3] * 105 + [4] * 128 + [5] * 134
    chosen = [levels[i] for i in choose_math_problems(levels)]
    for level in range(1, 6):
        assert chosen.count(level) == 40


def test_no_test_questions_in_train():
    train = {p["question"] for p in load_problems("train")}
    for name in ["val", "gsm8k", "math"]:
        questions = {p["question"] for p in load_problems(name)}
        assert not train & questions


def test_rewards():
    completions = [
        [{"role": "assistant", "content": r"\boxed{4}"}],
        [{"role": "assistant", "content": r"\boxed{5}"}],
        [{"role": "assistant", "content": "the answer is 4"}],
    ]
    assert accuracy_reward(completions, solution=[4, 4, 4]) == [1, 0, 1]
    assert format_reward(completions) == [1, 1, 0]
