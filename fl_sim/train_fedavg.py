# fl_sim/train_fedavg.py
import os
import random
import numpy as np
from typing import Dict, Tuple, List

import torch
from torch.utils.data import DataLoader
from concurrent.futures import ThreadPoolExecutor, as_completed

from data_partition import (
    get_cifar10_datasets,
    build_class_to_indices,
    dirichlet_partition_indices,
    build_client_subsets,
    save_distribution_csv,
)
from model import create_model
from utils import (
    get_device,
    make_optimizer,
    train_one_epoch_logged,
    evaluate_logged,
    get_state_dict,
    set_state_dict,
    fedavg,
    METRICS_PATH_DEFAULT,
    init_metrics_csv,
)

def local_train_once(
    global_state: Dict[str, torch.Tensor],
    client_subset,
    batch_size: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    round_idx: int,
    device: torch.device,
    metrics_path: str,
    num_classes: int,
) -> Tuple[Dict[str, torch.Tensor], int]:
    model = create_model(num_classes=num_classes).to(device)
    set_state_dict(model, global_state)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, lr=lr, momentum=momentum, weight_decay=weight_decay)
    loader = DataLoader(client_subset, batch_size=batch_size, shuffle=True, num_workers=0)
    _tr_loss, _tr_acc, _, _ = train_one_epoch_logged(
        model, loader, criterion, optimizer, device, round_idx=round_idx, client_id=-1, metrics_path=metrics_path
    )
    updated_state = get_state_dict(model)
    return updated_state, len(client_subset)

def evaluate_global_round(
    global_state: Dict[str, torch.Tensor],
    test_dataset,
    round_idx: int,
    device: torch.device,
    metrics_path: str,
    num_classes: int,
) -> Tuple[float, float]:
    model = create_model(num_classes=num_classes).to(device)
    set_state_dict(model, global_state)
    criterion = torch.nn.CrossEntropyLoss()
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=0)
    te_loss, te_acc = evaluate_logged(model, test_loader, criterion, device, round_idx=round_idx, metrics_path=metrics_path)
    return te_loss, te_acc

def main():
    # Reproducibility and paths
    SEED = 42
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    os.makedirs("artifacts", exist_ok=True)
    init_metrics_csv(METRICS_PATH_DEFAULT)

    # Data
    train_dataset, test_dataset, num_classes = get_cifar10_datasets("./data")
    len_train = len(train_dataset)
    class_to_indices = build_class_to_indices(train_dataset, num_classes)

    NUM_CLIENTS = 16
    ALPHA = 0.3
    client_to_indices, hist_rows = dirichlet_partition_indices(
        class_to_indices, num_clients=NUM_CLIENTS, alpha=ALPHA, num_classes=num_classes, seed=SEED
    )
    client_subsets = build_client_subsets(train_dataset, client_to_indices)
    save_distribution_csv(hist_rows, "artifacts/client_distribution.csv")
    print(f"Rebuilt client_subsets: {len(client_subsets)} Total assigned: {sum(len(s) for s in client_subsets.values())} Expected: {len_train}")

    # FL config
    R = 50
    CLIENT_IDS = list(range(NUM_CLIENTS))
    BATCH_SIZE = 32
    LR = 0.1
    MOMENTUM = 0.9
    WD = 5e-4
    MAX_WORKERS = min(8, len(client_subsets))
    device = get_device(force_cpu=False)
    print("Using device:", device)

    # Initialize global model
    global_model = create_model(num_classes=num_classes).to(device)
    global_state = get_state_dict(global_model)

    for r in range(R):
        print(f"\n=== Round {r} ===")
        broadcast_state = {k: v.clone() for k, v in global_state.items()}

        futures = []
        client_results: List[Tuple[Dict[str, torch.Tensor], int]] = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for cid in CLIENT_IDS:
                futures.append(
                    ex.submit(
                        local_train_once,
                        broadcast_state,
                        client_subsets[cid],
                        BATCH_SIZE,
                        LR,
                        MOMENTUM,
                        WD,
                        r,
                        device,
                        METRICS_PATH_DEFAULT,
                        num_classes,
                    )
                )
            for fut in as_completed(futures):
                state, n = fut.result()
                client_results.append((state, n))

        # Aggregate
        global_state = fedavg(client_results)

        # Global eval
        te_loss, te_acc = evaluate_global_round(global_state, test_dataset, round_idx=r, device=device, metrics_path=METRICS_PATH_DEFAULT, num_classes=num_classes)
        print(f"Round {r} | test_loss={te_loss:.4f} acc={te_acc:.3f}")

    # Save final model checkpoint
    final_ckpt_path = "artifacts/global_model.pt"
    os.makedirs("artifacts", exist_ok=True)
    torch.save({"state_dict": global_state, "num_classes": num_classes}, final_ckpt_path)
    print("Saved global model to:", final_ckpt_path)

if __name__ == "__main__":
    main()
