# protein-ft

Full-parameter fine-tuning of a protein language model on fitness-landscape prediction tasks, evaluated under a
leakage-free, multi-seed protocol.

## Overview

Companion to [genome-ft](https://github.com/ankurgenomics/genome-ft) (full-parameter fine-tuning of Nucleotide
Transformer v2 on DNA) and [genome-arch](https://github.com/ankurgenomics/genome-arch) (from-scratch DNA
architecture design). protein-ft applies the same fine-tuning discipline to the protein domain: every parameter of
[ESM2](https://github.com/facebookresearch/esm) (Meta, MIT license) updated, not LoRA, not a frozen backbone with a
linear head bolted on.

## The question

Is full-parameter fine-tuning actually worth its cost for protein fitness-landscape prediction, or does a much
cheaper frozen-embedding linear probe get you most of the way there? This is a genuinely live, unsettled question
in the field: published results on protein LM adaptation go both directions — full fine-tuning wins on some setups,
while parameter-efficient and even fully-frozen approaches come close (or match) on others, and which one holds
depends on the task and data regime rather than a fixed rule.

That's a real resource-allocation question, not an academic one. If frozen embeddings get 95% of the way there,
full fine-tuning an entire foundation model for every downstream task is wasted compute. If they don't, the cost is
justified. protein-ft measures this directly on GB1 and thermostability — fine-tuned vs. frozen-embedding baseline,
same data, same protocol — instead of assuming fine-tuning is worth it by default.

ESM2 is also the backbone underneath ESMFold — the model named directly in the protein language model requirement
most genomic/protein foundation model roles list.

## Method

Full-parameter fine-tuning of ESM2, checkpoint size chosen for single-GPU affordability (8M-150M parameter range,
not the largest available). Every weight updated during fine-tuning, matching genome-ft's approach on Nucleotide
Transformer v2 rather than adapter-based tuning.

## Task and data

Primary: [FLIP](https://benchmark.protein.properties/) (Fitness Landscape Inference for Proteins) benchmark,
GB1 domain fitness landscape — one of the best-characterized epistatic fitness landscapes in the field, with
predefined splits built specifically to test generalization rather than memorization (the "low-vs-high" and
"sampled" splits withhold entire regions of sequence space from training, not just random variants).

Secondary: FLIP's thermostability task, for a second, independent signal on whether fine-tuning generalizes across
task types within the same model.

## Evaluation

FLIP's predefined, leakage-aware splits — not a random split, since GB1's combinatorial variant space makes naive
random splitting trivially memorizable. Test set scored once per selected checkpoint. Multiple random seeds,
variance reported. A frozen-ESM2-embeddings-plus-linear-probe baseline is measured under the identical pipeline,
mirroring genome-ft's base-model comparison, so the fine-tuning gain is measured, not assumed.

## Implementation order

Data pipeline first: FLIP task download, split handling, and a frozen-embedding linear-probe baseline to
sanity-check the labels and set the floor fine-tuning needs to beat. Then the full-parameter fine-tuning loop,
multi-seed. Then the write-up: fine-tuned vs. frozen-embedding baseline, with published FLIP leaderboard numbers
cited as context only, never as a controlled comparison.

`src/model.py` implements both adaptation modes on a shared ESM2 backbone (via Hugging Face `transformers`), with
tests in `tests/test_model.py` (`python -m pytest tests/`) that specifically check the claim the whole comparison
depends on: full fine-tune moves every backbone parameter, frozen-probe mode produces exactly zero gradient into
the backbone.

`src/data.py` and `src/train.py` implement the full pipeline against the live FLIP GB1 dataset on the Hugging Face
hub, evaluated with Spearman correlation (the metric FLIP itself uses, not MSE, which is training loss only). A
500-example, 1-epoch smoke run in frozen-probe mode finished with `test_rho: 0.093` (51,521 trainable parameters
out of 7.56M total) — a small positive signal from a tiny probe on a handful of examples, not a real result. The
real question this project answers needs the full dataset, multiple seeds, and both modes run on rented GPU, not a
laptop CPU smoke test.

## Related work

- [ESM2](https://github.com/facebookresearch/esm) (Meta) — the protein language model being fine-tuned
- ESMFold — structure predictor built on ESM2
- [FLIP](https://benchmark.protein.properties/) (Dallago et al., 2021) — the evaluation benchmark
- [genome-ft](https://github.com/ankurgenomics/genome-ft) — same fine-tuning discipline, DNA domain
- [genome-arch](https://github.com/ankurgenomics/genome-arch) — from-scratch architecture design, DNA domain

## License

MIT
