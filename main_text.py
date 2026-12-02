"""Entry point for the text FLARE pipeline on AG News and BERT."""

import argparse
import json
import os
import random
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None

try:
    from transformers import AutoModel, AutoTokenizer
except ImportError:
    AutoModel = None
    AutoTokenizer = None

from algorithm.FLARE_TEXT import evaluate_layers_and_ensemble


class AGNewsDataset(Dataset):
    def __init__(self, dataset, tokenizer, max_length: int):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        item = self.dataset[int(index)]
        encoded = self.tokenizer(
            str(item["text"]),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(int(item["label"]), dtype=torch.long),
        }


def partition_clients(labels: np.ndarray, num_clients: int, alpha: float, seed: int) -> List[List[int]]:
    if num_clients < 1 or num_clients > len(labels):
        raise ValueError("num_clients must be between 1 and the number of training examples")
    if alpha <= 0:
        raise ValueError("dirichlet_alpha must be positive")

    rng = np.random.default_rng(seed)
    clients: List[List[int]] = [[] for _ in range(num_clients)]
    for class_id in np.unique(labels):
        indices = np.flatnonzero(labels == class_id)
        rng.shuffle(indices)
        proportions = rng.dirichlet(np.full(num_clients, alpha))
        split_points = (np.cumsum(proportions)[:-1] * len(indices)).astype(np.int64)
        for client_id, shard in enumerate(np.split(indices, split_points)):
            clients[client_id].extend(shard.tolist())

    for empty_id in [i for i, values in enumerate(clients) if not values]:
        donor_id = max(range(num_clients), key=lambda i: len(clients[i]))
        clients[empty_id].append(clients[donor_id].pop())
    for values in clients:
        rng.shuffle(values)
    return clients


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FLARE on BERT and AG News")
    parser.add_argument("--model_name", default="bert-base-uncased")
    parser.add_argument("--cache_dir", default="./data/hf_cache")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--num_clients", type=int, default=100)
    parser.add_argument("--dirichlet_alpha", type=float, default=0.1)
    parser.add_argument("--pooling", default="cls")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    layers = [1, 2, 3, 4]

    print(f"Device: {device}")
    print(f"Loading {args.model_name} and AG News")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, cache_dir=args.cache_dir)
    backbone = AutoModel.from_pretrained(args.model_name, cache_dir=args.cache_dir).to(device)
    backbone.eval()

    raw_train = load_dataset("ag_news", split="train", cache_dir=args.cache_dir)
    raw_test = load_dataset("ag_news", split="test", cache_dir=args.cache_dir)
    train_dataset = AGNewsDataset(raw_train, tokenizer, args.max_length)
    test_dataset = AGNewsDataset(raw_test, tokenizer, args.max_length)
    labels = np.asarray(raw_train["label"], dtype=np.int64)
    client_indices = partition_clients(labels, args.num_clients, args.dirichlet_alpha, args.seed)

    loader_options = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    client_loaders = [DataLoader(Subset(train_dataset, indices), **loader_options) for indices in client_indices]
    eval_loader = DataLoader(test_dataset, **loader_options)

    joint_acc, adaptive_coupling_coefficient = evaluate_layers_and_ensemble(
        backbone=backbone,
        client_loaders=client_loaders,
        eval_loader=eval_loader,
        device=device,
        layer_nums=layers,
        pooling=args.pooling,
        ridge_reg=1e-3,
        dataset_name="ag_news",
        num_classes=4,
    )

    print(f"  FLARE joint classification accuracy: {joint_acc:.2f}%")


if __name__ == "__main__":
    main()
