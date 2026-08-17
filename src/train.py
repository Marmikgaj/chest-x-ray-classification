import copy
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader


def train_model(
    device: torch.device,
    model: nn.Module,
    dataloaders: Dict[str, DataLoader],
    optimizer: torch.optim.Optimizer,
    scheduler: _LRScheduler,
    criterion: nn.Module,
    num_epochs: int,
    num_classes: int,
    is_inception: bool = False,
    profiler: bool = False,
) -> Tuple[nn.Module, Optional[object], dict, dict]:
    """Train a single-label (multiclass) model and return history dicts.

    The best model weights (by validation accuracy) are restored before
    returning. History dicts hold accuracy, loss, predictions and targets for
    both the training and validation splits.
    """
    start = time.time()

    val_history = _init_history()
    train_history = _init_history()

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    prof = None
    total_steps = len(dataloaders["train"])

    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print("-" * 10)

        for phase in ["train", "val"]:
            model.train() if phase == "train" else model.eval()

            running_loss = 0.0
            running_corrects = 0
            targets_batch = []
            outputs_batch = []

            for i, (inputs, labels) in enumerate(dataloaders[phase]):
                inputs = inputs.to(device)
                labels = labels.to(device)

                for param in model.parameters():
                    param.grad = None

                with torch.set_grad_enabled(phase == "train"):
                    if is_inception and phase == "train":
                        outputs, aux_outputs = model(inputs)
                        loss1 = criterion(outputs, labels)
                        loss2 = criterion(aux_outputs, labels)
                        loss = loss1 + 0.4 * loss2
                    else:
                        outputs, prof = _forward(model, inputs, profiler)
                        loss = criterion(outputs, labels)

                    _, preds = torch.max(outputs, 1)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                with torch.no_grad():
                    curr_loss = loss.item()
                    running_loss += curr_loss * inputs.size(0)
                    curr_acc = torch.sum(preds == labels.data)
                    running_corrects += curr_acc

                    outputs_batch.append(preds)
                    targets_batch.append(labels.data)

                if i % 100 == 0:
                    print(
                        f"Epoch [{epoch + 1}/{num_epochs}], Step [{i}/{total_steps}], "
                        f"Loss: {curr_loss:.4f}, Accuracy: {curr_acc / preds.shape[0]:.2f}%"
                    )

            with torch.no_grad():
                epoch_loss = running_loss / len(dataloaders[phase].dataset)
                epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)
                print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

                if phase == "val" and epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())

                history = val_history if phase == "val" else train_history
                _record_epoch(history, epoch_acc, epoch_loss, outputs_batch, targets_batch)

        scheduler.step()
        print()

    time_elapsed = time.time() - start
    print(
        "Training complete in {:.0f}m {:.0f}s".format(
            time_elapsed // 60, time_elapsed % 60
        )
    )
    print(f"Best val Acc: {best_acc:4f}")

    model.load_state_dict(best_model_wts)
    return model, prof, val_history, train_history


def _init_history() -> dict:
    return {"acc": [], "loss": [], "targets": [], "outputs": []}


def _forward(
    model: nn.Module,
    inputs: torch.Tensor,
    profiler: bool,
):
    """Run a forward pass, optionally capturing a PyTorch profiler trace."""
    if profiler:
        import torch.autograd.profiler as tprofiler

        with tprofiler.profile(with_stack=True, profile_memory=True) as prof:
            outputs = model(inputs)
    else:
        prof = None
        outputs = model(inputs)

    return outputs, prof


def _record_epoch(
    history: dict,
    epoch_acc,
    epoch_loss: float,
    outputs_batch: list,
    targets_batch: list,
) -> None:
    outputs_np = np.concatenate([o.cpu().detach().numpy() for o in outputs_batch])
    targets_np = np.concatenate([t.cpu().detach().numpy() for t in targets_batch])
    history["outputs"].append(outputs_np)
    history["targets"].append(targets_np)
    history["acc"].append(epoch_acc.item())
    history["loss"].append(epoch_loss)