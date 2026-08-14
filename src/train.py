"""Training script for protein-ft: full fine-tune vs. frozen-probe, same data,
same protocol, on FLIP GB1.

Metric is Spearman correlation between predicted and true fitness score,
matching the convention FLIP itself uses (this is a ranking/fitness-landscape
task, not classification) -- not MSE, which is only the training loss.

Usage:
    python -m src.train --mode frozen --max_train 500 --epochs 1
    python -m src.train --mode finetune --max_train 500 --epochs 1
"""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from src.data import load_flip_gb1
from src.model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_batches(split: dict, batch_size: int):
    n = len(split["labels"])
    for i in range(0, n, batch_size):
        input_ids = torch.tensor(split["input_ids"][i : i + batch_size])
        attention_mask = torch.tensor(split["attention_mask"][i : i + batch_size])
        labels = torch.tensor(split["labels"][i : i + batch_size], dtype=torch.float32)
        yield input_ids, attention_mask, labels


@torch.no_grad()
def evaluate(model, split: dict, batch_size: int, device: str) -> float:
    model.eval()
    preds, targets = [], []
    for input_ids, attention_mask, labels in to_batches(split, batch_size):
        out = model(input_ids.to(device), attention_mask.to(device))
        preds.extend(out.cpu().tolist())
        targets.extend(labels.tolist())
    rho, _ = spearmanr(preds, targets)
    return float(rho)


def run(
    mode: str,
    pretrained_name: str,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    max_train: int | None,
    device: str = "cpu",
) -> dict:
    assert mode in ("finetune", "frozen")
    set_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
    train, val, test = load_flip_gb1(tokenizer)

    if max_train is not None:
        for k in train:
            train[k] = train[k][:max_train]
        # Cap eval sets too for fast local smoke runs -- a correctness check
        # doesn't need the full 1,745-example validation/test splits, only the
        # real run (on rented GPU, see README) does.
        for split in (val, test):
            for k in split:
                split[k] = split[k][: max(max_train // 2, 32)]

    model = build_model(pretrained_name, freeze_backbone=(mode == "frozen")).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    best_val_rho, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for input_ids, attention_mask, labels in to_batches(train, batch_size):
            optimizer.zero_grad()
            out = model(input_ids.to(device), attention_mask.to(device))
            loss = F.mse_loss(out, labels.to(device))
            loss.backward()
            optimizer.step()

        val_rho = evaluate(model, val, batch_size, device)
        if val_rho > best_val_rho:
            best_val_rho, best_state = val_rho, {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_rho = evaluate(model, test, batch_size, device)

    return {
        "mode": mode,
        "seed": seed,
        "trainable_params": model.trainable_parameter_count(),
        "total_params": model.total_parameter_count(),
        "best_val_rho": best_val_rho,
        "test_rho": test_rho,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["finetune", "frozen"], default="frozen")
    parser.add_argument("--pretrained_name", default="facebook/esm2_t6_8M_UR50D")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_train", type=int, default=None, help="Truncate training set (for fast local runs)")
    args = parser.parse_args()

    result = run(
        args.mode, args.pretrained_name, args.seed, args.epochs,
        args.batch_size, args.lr, max_train=args.max_train,
    )
    print(result)


if __name__ == "__main__":
    main()
