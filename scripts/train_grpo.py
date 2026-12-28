"""GRPO training on the GSM8K train set.

Example: python -m scripts.train_grpo --config configs/accuracy.yaml --output outputs/accuracy
"""
import argparse
import json

import yaml
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from src.data import load_problems
from src.generate import save_fp16_model
from src.prompt import BASE_MODEL, make_messages
from src.rewards import get_rewards

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--output", required=True)


def main():
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)

    train_data = []
    for problem in load_problems("train"):
        train_data.append({
            "prompt": make_messages(problem["question"]),
            "solution": problem["solution"],
        })

    reward_functions, reward_weights = get_rewards(config["reward"])

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )

    # each step uses 8 problems x 8 answers = 64 answers,
    # split into 8 smaller batches to save memory
    training_args = GRPOConfig(
        output_dir=args.output,
        seed=config["seed"],
        max_steps=config["max_steps"],
        learning_rate=config["learning_rate"],
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=8,
        # GRPO settings (by default TRL uses the DAPO loss and beta=0)
        loss_type="grpo",
        num_generations=config["num_generations"],
        beta=config["beta"],
        epsilon=0.2,
        scale_rewards="group",
        reward_weights=reward_weights,
        temperature=1.0,
        max_completion_length=768,
        # T4 does not support bf16
        fp16=True,
        bf16=False,
        model_init_kwargs={"dtype": "float16"},
        # vLLM and training share the same GPU
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.35,
        vllm_max_model_length=1536,
        logging_steps=1,
        save_steps=100,
        report_to="none",
    )

    model_folder = args.output + "/base_fp16"
    save_fp16_model(model_folder)

    trainer = GRPOTrainer(
        model=model_folder,
        reward_funcs=reward_functions,
        args=training_args,
        train_dataset=Dataset.from_list(train_data),
        peft_config=lora_config,
    )
    # save the real model name in the adapter instead of the local folder
    trainer.model.peft_config["default"].base_model_name_or_path = BASE_MODEL

    trainer.train()
    trainer.save_model(args.output + "/final")
    with open(args.output + "/log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)


if __name__ == "__main__":
    main()
