# lora-from-scratch

LoRA (Low-Rank Adaptation) implemented from scratch with numpy, on synthetic data. A frozen 64x64 weight matrix needs to adapt to a target that differs from it by a rank-4 update. The script trains full fine-tuning and LoRA at ranks 1, 2, 4 and 8 with hand-written gradient descent, then compares trainable parameters and final loss.

Companion demo for the BlogLLM article: https://blogllm.com/p/interview-fine-tuning-lora

## Run it

```bash
pip install numpy matplotlib
python3 demo.py
```

It prints the table below and saves loss curves to `results.png`. The run is seeded (seed 0), so you should get the same numbers.

![LoRA vs full fine-tuning loss curves on synthetic regression](results.png)

## Real output

Captured from an actual run of `python3 demo.py`:

```text
SYNTHETIC DATA: randomly generated regression, not a real model or dataset.
d_in=64, d_out=64, samples=512, true update rank=4, noise std=0.05, seed=0
MSE before adaptation: 0.465852   steps: 800

method                trainable params   % of full     final MSE
----------------------------------------------------------------
full fine-tuning                  4096     100.00%      0.002189
LoRA rank 1                        128       3.12%      0.208696
LoRA rank 2                        256       6.25%      0.080383
LoRA rank 4                        512      12.50%      0.002459
LoRA rank 8                       1024      25.00%      0.002454

Parameter count example, one 4096x4096 layer at rank 8:
  full=16777216, lora=65536, 0.391 percent

Saved results.png
```

## What to notice

- Before adaptation the MSE is 0.465852. Full fine-tuning (4096 trainable parameters) reaches 0.002189.
- LoRA rank 4 reaches 0.002459 with 512 trainable parameters, 12.50 percent of full. Rank 8 (1024 parameters, 25.00 percent) reaches 0.002454, barely better, because the true update in this synthetic setup has rank 4, so extra rank has nothing left to express.
- Rank 1 (128 parameters) stalls at 0.208696 and rank 2 (256 parameters) at 0.080383. Too little rank means the update simply cannot represent the change the task needs.
- The parameter math scales: one 4096x4096 layer at rank 8 trains 65536 parameters instead of 16777216, which is 0.391 percent.

## Limits

- The data is synthetic: random inputs, a made-up target weight, small added noise. This is not a language model, not real text, and the loss numbers say nothing about any real fine-tuning job.
- The true update was constructed with rank 4, which flatters LoRA. Real task updates are not exactly low rank; the LoRA paper's claim is that they are close enough in practice, and that is an empirical finding, not a guarantee.
- One matrix, full-batch gradient descent, no optimiser state, no quantisation. Memory savings in real training also come from optimiser states and activations, which this demo does not model.

## Sources

- Hu et al. (2021), "LoRA: Low-Rank Adaptation of Large Language Models": https://arxiv.org/abs/2106.09685
