# SDA CIFAR-10 Reimplementation

This folder contains a compact, self-contained reimplementation of **Synthetic-Domain Alignment (SDA)** scoped to CIFAR-10 together with the proposed **Synthetic-Domain Knowledge Distillation (SDKD)** improvement. Everything needed for the final project submission—code, data artifacts, checkpoints, experiments, plots, and write-up—lives here.

## Layout

| Path | Description |
|------|-------------|
| `src/` | Reusable tooling (data pipelines, diffusion helpers, training/eval scripts, aggregation utilities). |
| `artifacts/` | Generated datasets and checkpoints (`*.pt` + `.meta.json`). |
| `experiments/` | Evaluation JSONs (accuracy + confusion matrices) and the aggregated `summary.csv`. |
| `plots/` | Visualization assets such as `accuracy_overview.png`. |
| `report.md` | Project report describing methodology, results, and SDKD. |
| `LOG.md` | Chronological record of every high-level command that produced the submission. |

## Quick Start

```bash
cd Diffusion-Driven-Test-Time-Adaptation-via-Synthetic-Domain-Alignment

# Train or fine-tune classifiers
PYTHONPATH=. python -m submission.src.train_classifier --help

# Generate synthetic diffusion samples (pseudo-labeled)
PYTHONPATH=. python -m submission.src.generate_synthetic \
  --checkpoint submission/artifacts/checkpoints/resnet18_clean.pt \
  --output-path submission/artifacts/cifar10_synthetic.pt

# Create corrupted + diffusion-aligned CIFAR-10 targets
PYTHONPATH=. python -m submission.src.align_target --apply-diffusion

# Evaluate checkpoints on clean/corrupted/aligned data
PYTHONPATH=. python -m submission.src.eval_classifier --help
```

## Reproducing Reported Numbers

1. Train the clean source model (15 epochs) via `train_classifier` with default arguments.
2. Run `generate_synthetic.py` to sample and pseudo-label 6k diffusion images.
3. Run `align_target.py --apply-diffusion` to build the CIFAR-10-C* benchmark split and its aligned counterpart.
4. Fine-tune the SDA model (`--train-on synthetic --init-checkpoint ...`), then the SDKD variant (`--train-on mixed --teacher-path ... --kd-weight 0.7 --kd-temperature 3.0`).
5. Evaluate all checkpoints with `eval_classifier` on clean, corrupted, and aligned splits; results land in `submission/experiments/`.
6. Summarize with `PYTHONPATH=. python submission/src/aggregate_results.py` to regenerate `summary.csv` and `plots/accuracy_overview.png`.

The exact commands for the delivered submission are listed in `LOG.md`, and the key metrics are discussed in `report.md`.
