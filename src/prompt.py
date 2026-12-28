BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def make_messages(question):
    return [{"role": "user", "content": question + "\n" + INSTRUCTION}]
