"""Entry point for the image FLARE pipeline on CIFAR-10 and MobileNetV2."""

import argparse
import json
import random
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

try:
    from torchvision import datasets, transforms
except ImportError:
    datasets = None
    transforms = None

from algorithm.FLARE_IMG import (
    aggregate_joint_layer_stats,
    collect_ridge_stats,
    compute_adaptive_coupling_coefficient,
    extract_layer_features,
    ridge_predict_scores,
    build_joint_FLARE_from_stats,
)
from models.mobilenetv2 import mobilenetv2


def _load_task_info() -> dict:
    task_info_path = Path(__file__).resolve().parent / "FL_TaskInfo"
    client_indices_file = task_info_path / "client_indices.json"
    if not client_indices_file.is_file():
        raise FileNotFoundError("Could not find FL_TaskInfo/client_indices.json")

    with client_indices_file.open("r", encoding="utf-8") as handle:
        task_info = json.load(handle)

    model_candidates = (
        task_info_path / "model_path.json",
        task_info_path / "model_path.yml",
        task_info_path / "model_path.yaml",
    )
    for candidate in model_candidates:
        if candidate.is_file():
            if candidate.suffix.lower() in {".yml", ".yaml"}:
                try:
                    import yaml
                except ImportError as exc:
                    raise ImportError("Reading model_path.yml requires pyyaml. Install with `pip install pyyaml`." ) from exc
                with candidate.open("r", encoding="utf-8") as handle:
                    task_info["model_paths"] = yaml.safe_load(handle)
            else:
                with candidate.open("r", encoding="utf-8") as handle:
                    task_info["model_paths"] = json.load(handle)
            task_info["model_source"] = str(candidate)
            break
    return task_info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-layer FLARE with MobileNetV2 on CIFAR-10")
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--checkpoint", default=None, help="Optional MobileNetV2 state_dict checkpoint")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--num_clients", type=int, default=100)
    parser.add_argument("--dirichlet_alpha", type=float, default=0.1)
    parser.add_argument("--target_dim", type=int, default=1024)
    parser.add_argument("--ridge_reg", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--download", action="store_true")
    return parser.parse_args()


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str, device: torch.device) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must contain a model state_dict")
    state_dict = {key.removeprefix("module."): value for key, value in checkpoint.items()}
    model.load_state_dict(state_dict, strict=True)


def main() -> None:
    args = parse_args()
    task_info = _load_task_info()
    if datasets is None or transforms is None:
        raise ImportError("Missing dependency: install torchvision with `pip install torchvision`.")

    train_indices_map = task_info.get("train", {})
    if not train_indices_map:
        raise ValueError("FL_TaskInfo/client_indices.json does not contain train client indices")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    layers = [1, 2, 3, 4]

    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    transform = transforms.Compose([transforms.ToTensor(), normalize])
    train_dataset = datasets.CIFAR10(args.data_dir, train=True, download=args.download, transform=transform)
    test_dataset = datasets.CIFAR10(args.data_dir, train=False, download=args.download, transform=transform)
    client_indices = [list(map(int, train_indices_map[str(client_id)])) for client_id in range(args.num_clients) if str(client_id) in train_indices_map]
    if not client_indices:
        raise ValueError("No usable client splits found in FL_TaskInfo/client_indices.json")

    loader_options = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    client_loaders = [DataLoader(Subset(train_dataset, indices), **loader_options) for indices in client_indices]
    test_loader = DataLoader(test_dataset, **loader_options)

    default_checkpoint = Path(__file__).resolve().parent / "FL_TaskInfo" / "cifar10_n100_f0.05_D0.1_fedavg_mobilenetv2.pth"
    if "model_paths" in task_info:
        model_paths = task_info["model_paths"]
        if isinstance(model_paths, dict):
            default_checkpoint = model_paths.get("mobilenetv2") or model_paths.get("mobilevnetv2") or default_checkpoint
        elif isinstance(model_paths, list) and model_paths:
            default_checkpoint = model_paths[0]

    model = mobilenetv2(num_classes=10).to(device)
    checkpoint_path = args.checkpoint or default_checkpoint
    if checkpoint_path:
        load_checkpoint(model, checkpoint_path, device)
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print("Warning: no checkpoint supplied; features come from a randomly initialized MobileNetV2.")
    model.eval()

    print("Computing baseline accuracy on the test set using the global model trained with FedAvg (N=100, participation rate=0.05, Dirichlet alpha=0.1, 500 rounds)...")
    baseline_scores_list = []
    baseline_targets_list = []
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device, non_blocking=True)
            baseline_scores_list.append(model(inputs).cpu())
            baseline_targets_list.append(targets.cpu())
    baseline_scores = torch.cat(baseline_scores_list, dim=0).numpy()
    baseline_targets = torch.cat(baseline_targets_list, dim=0).numpy()
    baseline_acc = float(100.0 * (np.argmax(baseline_scores, axis=1) == baseline_targets).mean())
    print(f"Baseline accuracy (loaded model on test set): {baseline_acc:.2f}%")

    print("[FLARE] Processing cross-layer joint statistics for Layer1-4...")
    client_updates = []
    for client_id, loader in enumerate(client_loaders):
        features_by_layer = {}
        stats_by_layer = {}
        labels_ref = None
        for layer_num in layers:
            X, y = extract_layer_features(model, loader, device, layer_num, 1024, 10, "mobilenetv2")
            if labels_ref is None:
                labels_ref = y
            elif not np.array_equal(labels_ref, y):
                raise RuntimeError("Sample order or labels differ across layers for the same client")
            features_by_layer[layer_num] = torch.from_numpy(X).double()
            stats_by_layer[layer_num] = collect_ridge_stats(X, y, 10)
        cross_outer = {
            (li, lj): features_by_layer[li].T @ features_by_layer[lj]
            for i, li in enumerate(layers)
            for lj in layers[i + 1:]
        }
        client_updates.append((stats_by_layer, cross_outer))
        print(f"[FLARE] Client {client_id + 1}/{len(client_loaders)} cross-layer statistics collected")

    aggregated_layers, aggregated_cross = aggregate_joint_layer_stats(client_updates, layers)

    print("[FLARE] Building the cross-layer joint Ridge classifier...")
    adaptive_adaptive_coupling_coefficient = compute_adaptive_coupling_coefficient(aggregated_layers[1]["class_counts"])
    class_sum_by_layer = {ln: aggregated_layers[ln]["class_sum"] for ln in layers}
    total_outer_by_layer = {ln: aggregated_layers[ln]["total_outer"] for ln in layers}
    total_counts = aggregated_layers[1]["total_count"]
    class_counts = aggregated_layers[1]["class_counts"]
    baseline_joint_ridge = build_joint_FLARE_from_stats(
        class_sum_by_layer=class_sum_by_layer,
        total_outer_by_layer=total_outer_by_layer,
        cross_outer=aggregated_cross,
        total_counts=total_counts,
        class_counts=class_counts,
        layer_nums=layers,
        reg=args.ridge_reg,
        adaptive_coupling_coefficient=0.0,
    )
    adaptive_joint_ridge = build_joint_FLARE_from_stats(
        class_sum_by_layer=class_sum_by_layer,
        total_outer_by_layer=total_outer_by_layer,
        cross_outer=aggregated_cross,
        total_counts=total_counts,
        class_counts=class_counts,
        layer_nums=layers,
        reg=args.ridge_reg,
        adaptive_coupling_coefficient=adaptive_adaptive_coupling_coefficient,
    )

    X_test_list = []
    y_test = None
    for layer_num in layers:
        X_test_layer, y_test_layer = extract_layer_features(
            model, test_loader, device, layer_num, args.target_dim, 10, "mobilenetv2"
        )
        if y_test is None:
            y_test = y_test_layer
        elif not np.array_equal(y_test, y_test_layer):
            raise RuntimeError("Test labels are inconsistent across layers")
        X_test_list.append(X_test_layer)

    if not np.array_equal(baseline_targets, y_test):
        raise RuntimeError("Baseline model labels and FLARE evaluation labels are inconsistent")

    X_joint_test = np.concatenate(X_test_list, axis=1)
    adaptive_scores, adaptive_classes = ridge_predict_scores(X_joint_test, adaptive_joint_ridge)
    adaptive_predictions = adaptive_classes[np.argmax(adaptive_scores, axis=1)]
    adaptive_acc = float(100.0 * (adaptive_predictions == y_test).mean())
    improvement = adaptive_acc - baseline_acc

    print(f"Adaptive joint Ridge accuracy: {adaptive_acc:.2f}%")
    print(f"Absolute improvement over the loaded global model: {improvement:+.2f} percentage points")


if __name__ == "__main__":
    main()
