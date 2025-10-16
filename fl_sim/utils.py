# fl_sim/utils.py
import os
import csv
import time
from typing import Dict, Tuple, List
import torch
from torch.utils.data import DataLoader

METRICS_PATH_DEFAULT = "artifacts/metrics.csv"

def get_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def make_optimizer(model, lr=0.1, momentum=0.9, weight_decay=5e-4):
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)

def accuracy_from_logits(logits, targets):
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        bs = images.size(0)
        total += bs
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
    return total_loss / total, total_correct / total

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        bs = images.size(0)
        total += bs
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
    return total_loss / total, total_correct / total

def init_metrics_csv(path: str = METRICS_PATH_DEFAULT):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = ["time", "round", "batch_num", "client_id", "train_loss", "train_acc", "phase"]
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(header)

def train_one_epoch_logged(
    model,
    loader,
    criterion,
    optimizer,
    device,
    round_idx: int,
    client_id: int,
    metrics_path: str = METRICS_PATH_DEFAULT,
):
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    batch_idx = 0
    start_time = time.time()
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            acc = (logits.argmax(dim=1) == targets).float().mean().item()
        bs = images.size(0)
        total += bs
        total_loss += loss.item() * bs
        total_correct += int((logits.argmax(dim=1) == targets).sum().item())
        now = time.time()
        row = [f"{now:.3f}", round_idx, batch_idx, client_id, f"{loss.item():.6f}", f"{acc:.6f}", "train"]
        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        batch_idx += 1
    epoch_loss = total_loss / total if total > 0 else float("nan")
    epoch_acc = total_correct / total if total > 0 else float("nan")
    return epoch_loss, epoch_acc, batch_idx, time.time() - start_time

@torch.no_grad()
def evaluate_logged(model, loader, criterion, device, round_idx: int, metrics_path: str = METRICS_PATH_DEFAULT):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        bs = images.size(0)
        total += bs
        total_loss += loss.item() * bs
        total_correct += int((logits.argmax(dim=1) == targets).sum().item())
    te_loss = total_loss / total if total > 0 else float("nan")
    te_acc = total_correct / total if total > 0 else float("nan")
    now = time.time()
    row = [f"{now:.3f}", round_idx, -1, -1, f"{te_loss:.6f}", f"{te_acc:.6f}", "test"]
    with open(metrics_path, "a", newline="") as f:
        csv.writer(f).writerow(row)
    return te_loss, te_acc

def get_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

def set_state_dict(model: torch.nn.Module, state: Dict[str, torch.Tensor]) -> None:
    model.load_state_dict(state, strict=True)

def fedavg(client_states: List[Tuple[Dict[str, torch.Tensor], int]]) -> Dict[str, torch.Tensor]:
    total = sum(n for _, n in client_states)
    assert total > 0, "Total samples must be > 0"
    agg = None
    for state, n in client_states:
        w = n / total
        if agg is None:
            agg = {k: v.float() * w for k, v in state.items()}
        else:
            for k in agg.keys():
                agg[k] += state[k].float() * w
    return {k: v.to(dtype=torch.float32) for k, v in agg.items()}
