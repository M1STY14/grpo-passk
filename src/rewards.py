import random

from src.grading import is_correct_gsm8k, last_boxed

# TRL gives each function a list of completions and the dataset columns (e.g. solution).
# The function returns one reward for each completion.


def accuracy_reward(completions, solution, **kwargs):
    rewards = []
    for completion, correct in zip(completions, solution):
        text = completion[0]["content"]
        rewards.append(1.0 if is_correct_gsm8k(text, correct) else 0.0)
    return rewards


def format_reward(completions, **kwargs):
    rewards = []
    for completion in completions:
        text = completion[0]["content"]
        rewards.append(1.0 if last_boxed(text) is not None else 0.0)
    return rewards


def random_reward(completions, **kwargs):
    """Control: a reward that has nothing to do with the answer."""
    return [float(random.random() < 0.5) for _ in completions]


def get_rewards(name):
    """Return the reward functions and their weights.

    Rewards with weight 0 do not affect training, but we can see them in the logs.
    """
    functions = [accuracy_reward, format_reward, random_reward]
    if name == "accuracy":
        return functions, [1.0, 0.0, 0.0]
    if name == "format":
        return functions, [1.0, 0.2, 0.0]
    if name == "random":
        return functions, [0.0, 0.0, 1.0]
    raise ValueError("Unknown reward: " + name)
