import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.prompt import BASE_MODEL, make_messages


def save_fp16_model(folder, adapter=None):
    """Save the model in fp16, because the T4 GPU does not support bf16.

    If a LoRA adapter is given, it is merged into the model first.
    """
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()

    model.to(torch.float16).save_pretrained(folder)
    AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(folder)


def generate(model_folder, problems, n, max_tokens, seed):
    """For each problem return one greedy answer and n sampled answers."""
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_folder, dtype="float16", max_model_len=2560,
              gpu_memory_utilization=0.85, seed=seed)
    prompts = [make_messages(p["question"]) for p in problems]

    greedy_params = SamplingParams(temperature=0, max_tokens=max_tokens)
    greedy = llm.chat(prompts, greedy_params)

    # for n answers vLLM uses seed, seed+1, seed+2..., so the seeds of
    # different problems must be far enough apart to not overlap
    sampling_params = []
    for p in problems:
        problem_seed = seed * 10_000_000 + p["id"] * 1000
        sampling_params.append(SamplingParams(
            n=n, temperature=0.6, top_p=0.95, max_tokens=max_tokens, seed=problem_seed))
    sampled = llm.chat(prompts, sampling_params)

    results = []
    for greedy_output, sampled_output in zip(greedy, sampled):
        results.append({
            "greedy": greedy_output.outputs[0].text,
            "samples": [o.text for o in sampled_output.outputs],
            "lengths": [len(o.token_ids) for o in sampled_output.outputs],
        })
    return results
