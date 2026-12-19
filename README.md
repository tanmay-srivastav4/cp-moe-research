# CP-MoE reproduction

![Python](https://img.shields.io/badge/Python-3670A0?style=plastic&logo=python&logoColor=ffdd54) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=plastic&logo=pytorch&logoColor=white) ![Transformers](https://img.shields.io/badge/Transformers-B45309?style=plastic&logo=huggingface&logoColor=white)

A PyTorch implementation of [CP-MoE: Consistency-Preserving Mixture-of-Experts for Continual Learning](https://arxiv.org/abs/2605.20247) (Liu, Nguyen and Salim, 2026).

When a language model is fine-tuned on one task after another, it tends to forget the earlier ones. CP-MoE reduces this with a pool of LoRA experts and a short trial run on each new task, which shows which experts suit the task and which weights to protect.

> **Status:** the method is implemented, but the paper's results have not been reproduced yet.

## How it works

For each new task:

1. **Probe:** a temporary LoRA expert trains briefly on a small sample of the task.
2. **Compare:** CKA similarity between the temporary expert and each stable expert sets a routing bias towards compatible experts.
3. **Protect:** the temporary expert's training path estimates which weights matter. These scores are added to each stable expert's importance, weighted by similarity.
4. **Train:** the temporary expert is discarded and the stable experts train on the task, with penalties for changing important weights and for uneven expert use.

| Part of the method | Code |
| :-- | :-- |
| MoE-LoRA layer, top-k routing, load-balancing loss | `src/cpmoe/modeling.py` |
| Temporary expert, CKA, weight importance, regularisation | `src/cpmoe/transient.py` |
| Continual training loop | `scripts/train_continual.py` |
| SuperNI tasks and data loading | `src/cpmoe/data.py` |
| Accuracy, ROUGE-L and summary metrics | `src/cpmoe/benchmark.py` |

## Quick start

Requires Python 3.10 or later.

```bash
git clone https://github.com/tanmay-srivastav4/cp-moe-research.git
cd cp-moe-research
pip install -e .
python scripts/train_continual.py --config configs/smoke_tiny.yaml
```

This trains a tiny, randomly initialised model on two toy tasks. It runs on a CPU and needs no Hugging Face token. Expect 0% accuracy: it only checks that the probe, training, evaluation and output files work.

## Run on SuperNI

1. Download the tasks from [Natural Instructions](https://github.com/allenai/natural-instructions).
2. Copy the 15 tasks used here into place:

   ```bash
   python scripts/prepare_superni.py --source path/to/natural-instructions/tasks
   ```

3. Train with one of the configs:

   ```bash
   python scripts/train_continual.py --config configs/superni_mistral7b_order1.yaml
   ```

| Config | Model | Purpose |
| :-- | :-- | :-- |
| `smoke_tiny` | Tiny random GPT-2 | Checks the code on toy data |
| `superni_mini_tiny` | Tiny random GPT-2 | Checks the SuperNI pipeline on 2 tasks |
| `superni_llama2_7b_kaggle_order1` | Llama-2-7B, 4-bit | Reduced run for Kaggle: 1 epoch, 500 training samples per task |
| `superni_mistral7b_order1` | Mistral-7B, 4-bit | Full 8-task order without gated model access |
| `superni_cpmoe_order1` | Llama-2-7B | Full 8-task order, closest to the paper |

- Llama-2 needs approved access on Hugging Face and an `HF_TOKEN` environment variable.
- The 4-bit configs also need `pip install bitsandbytes`.
- With two or more GPUs, memory limits are set for two 16 GB cards. Change `max_memory` in `scripts/train_continual.py` for larger ones.

## Output

Each run writes its config, per-task metrics and a `benchmark_summary.json` to the config's `output_dir`:

| Metric | Meaning | Better |
| :-- | :-- | :-- |
| AP | Average score across all tasks after the last one | Higher |
| AF | Average drop from each task's best earlier score | Lower |
| ZST | Average score on tasks never trained on | Higher |

## Citation

This repo is not affiliated with the paper's authors. 
```bibtex
@article{liu2026cpmoe,
  title   = {CP-MoE: Consistency-Preserving Mixture-of-Experts for Continual Learning},
  author  = {Liu, Yang and Nguyen, Toan and Salim, Flora D.},
  journal = {arXiv preprint arXiv:2605.20247},
  year    = {2026}
}
```
