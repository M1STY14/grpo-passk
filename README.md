# grpo-passk

**GRPO for mathematical reasoning in small language models.** Machine Learning course project 2026/2027, Faculty of Engineering, University of Rijeka.

Does GRPO training teach the model something new, or does it only sharpen what the model already knows? We compare the pass@k curves (k = 1 to 128) of Qwen2.5-0.5B-Instruct before and after GRPO, with three rewards: accuracy, accuracy + format, and a random reward as a control.

> Work in progress. Trained models and results are not published yet, so only the base model is available.

## Inference

Works on CPU, GPU and Mac (Python 3.12).

```bash
pip install -r requirements.txt
python infer.py "Ana has 3 boxes with 12 pencils each and gives away 7. How many are left?"
```

## Training and evaluation (GPU)

Use a clean virtual environment, because vLLM needs exact package versions.

```bash
pip install -r requirements-gpu.txt
python -m scripts.train_grpo --config configs/accuracy.yaml --output outputs/accuracy
python -m scripts.evaluate --dataset gsm8k --name accuracy --adapter outputs/accuracy/final
python -m scripts.analyze
python -m pytest
```

## Data

| Name | Source | Used for |
|---|---|---|
| train | GSM8K train without the 200 val problems | training |
| val | 200 problems from GSM8K train | choosing hyperparameters |
| gsm8k | 200 problems from GSM8K test (`data/gsm8k_test_subset.json`) | final evaluation |
| math | 200 problems from MATH-500, 40 from each difficulty level | final evaluation |

`results/<dataset>_<model>_seed<seed>/` contains the results for each model. The files with all generated answers are too big for Git, so only the summaries are included.

`results/baseline_hf/` is the first measurement of the base model, made with HF transformers. It used the default Qwen settings (`repetition_penalty=1.1`, `top_k=20`), so its pass@1 is lower (42.6%) than in the later runs (47.5%). We do not compare it with the trained models, only the tests use it.
