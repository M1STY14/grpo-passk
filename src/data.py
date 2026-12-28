import json
import random

from datasets import load_dataset

SEED = 42
VAL_SIZE = 200
MATH_PER_LEVEL = 40


def split_train_val(size):
    """Keep 200 problems from the GSM8K train set for validation."""
    val = random.Random(SEED).sample(range(size), VAL_SIZE)
    val = sorted(val)
    train = [i for i in range(size) if i not in val]
    return train, val


def choose_math_problems(levels):
    """Choose 40 problems from each of the 5 difficulty levels."""
    rng = random.Random(SEED)
    chosen = []
    for level in [1, 2, 3, 4, 5]:
        candidates = [i for i in range(len(levels)) if levels[i] == level]
        chosen += rng.sample(candidates, MATH_PER_LEVEL)
    return sorted(chosen)


def load_gsm8k(split, indices=None):
    dataset = load_dataset("openai/gsm8k", "main", split=split)
    if indices is None:
        indices = range(len(dataset))

    problems = []
    for i in indices:
        # in GSM8K the final answer comes after ####
        solution = dataset[i]["answer"].split("####")[1]
        solution = float(solution.replace(",", ""))
        problems.append({
            "id": i,
            "question": dataset[i]["question"],
            "solution": solution,
        })
    return problems


def load_math():
    dataset = load_dataset("HuggingFaceH4/MATH-500", split="test")
    problems = []
    for i in choose_math_problems(dataset["level"]):
        problems.append({
            "id": i,
            "question": dataset[i]["problem"],
            "solution": dataset[i]["answer"],
            "level": dataset[i]["level"],
        })
    return problems


def load_problems(name):
    if name == "gsm8k":
        with open("data/gsm8k_test_subset.json") as f:
            subset = json.load(f)
        return load_gsm8k("test", subset["indices"])

    if name == "math":
        return load_math()

    # train and val both come from the GSM8K train set
    problems = load_gsm8k("train")
    train, val = split_train_val(len(problems))
    if name == "train":
        return [problems[i] for i in train]
    if name == "val":
        return [problems[i] for i in val]
    raise ValueError("Unknown dataset: " + name)
