"""Generate model answers and compute pass@k.

Example: python -m scripts.evaluate --dataset gsm8k --name base
"""
import argparse
import gzip
import json
import os

import pandas as pd

from src.data import load_problems
from src.generate import generate, save_fp16_model
from src.grading import is_correct_gsm8k, is_correct_math, last_boxed
from src.passk import K_VALUES, pass_at_k_table

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, choices=["gsm8k", "math", "val"])
parser.add_argument("--name", required=True, help="model name used in the results, e.g. base")
parser.add_argument("--adapter", help="path to the LoRA adapter (the base model is used without it)")
parser.add_argument("--n", type=int, default=128, help="number of answers per problem")
parser.add_argument("--seed", type=int, default=42)


def main():
    args = parser.parse_args()
    output_folder = f"results/{args.dataset}_{args.name}_seed{args.seed}"
    os.makedirs(output_folder, exist_ok=True)

    if args.dataset == "math":
        max_tokens = 1024
        is_correct = is_correct_math
    else:
        max_tokens = 768
        is_correct = is_correct_gsm8k

    problems = load_problems(args.dataset)
    model_folder = f"outputs/fp16_{args.name}_{args.dataset}_{args.seed}"
    save_fp16_model(model_folder, args.adapter)
    results = generate(model_folder, problems, args.n, max_tokens, args.seed)

    rows = []
    with gzip.open(f"{output_folder}/samples.jsonl.gz", "wt") as f:
        for problem, result in zip(problems, results):
            samples = result["samples"]
            correct = [is_correct(text, problem["solution"]) for text in samples]
            boxed = [last_boxed(text) is not None for text in samples]
            f.write(json.dumps({**problem, **result, "correct": correct}) + "\n")

            rows.append({
                "id": problem["id"],
                "level": problem.get("level"),
                "correct": sum(correct),
                "greedy_correct": is_correct(result["greedy"], problem["solution"]),
                "boxed_rate": sum(boxed) / args.n,
                "mean_length": sum(result["lengths"]) / args.n,
                "truncated": sum(length >= max_tokens for length in result["lengths"]),
                "unique_samples": len(set(samples)),
            })

    df = pd.DataFrame(rows)
    df.to_csv(f"{output_folder}/per_problem.csv", index=False)

    curve = pass_at_k_table(df["correct"], args.n).mean(axis=0)
    summary = {
        "dataset": args.dataset,
        "name": args.name,
        "adapter": args.adapter,
        "seed": args.seed,
        "n": args.n,
        "pass_at_k": {k: float(value) for k, value in zip(K_VALUES, curve)},
        "greedy_accuracy": float(df["greedy_correct"].mean()),
        "unsolved": int((df["correct"] == 0).sum()),
        "boxed_rate": float(df["boxed_rate"].mean()),
        "mean_length": float(df["mean_length"].mean()),
        "truncated": int(df["truncated"].sum()),
    }
    with open(f"{output_folder}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


# needed because vLLM starts new processes that import this file again
if __name__ == "__main__":
    main()
