from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, multilabel_confusion_matrix
from torch.utils.data import DataLoader


def eval_model(
    device: torch.device,
    model: nn.Module,
    test_loader: DataLoader,
    is_inception: bool,
    num_classes: int = 7,
    threshold: float = 0.5,
) -> Dict:
    """Evaluate a multilabel model on a test set.

    Logits are thresholded per class at ``threshold`` to produce binary
    predictions. Returns accuracy, macro F1, multilabel confusion matrix and
    the raw predictions/targets.
    """
    for param in model.parameters():
        param.grad = None
    model.eval()

    outputs_batch = []
    targets_batch = []
    running_corrects = 0

    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        with torch.no_grad():
            if is_inception:
                outputs, _ = model(inputs)
            else:
                outputs = model(inputs)

            preds = torch.clone(outputs)
            preds[preds >= threshold] = 1
            preds[preds < threshold] = 0

            running_corrects += torch.sum(preds == labels.data)
            outputs_batch.append(preds)
            targets_batch.append(labels.data)

    outputs_np = np.concatenate([o.cpu().detach().numpy() for o in outputs_batch])
    targets_np = np.concatenate([t.cpu().detach().numpy() for t in targets_batch])

    test_acc = running_corrects.double() / (len(test_loader.dataset) * num_classes)
    test_f1 = f1_score(targets_np, outputs_np, average="macro")
    test_cm = multilabel_confusion_matrix(targets_np, outputs_np)

    return {
        "acc": test_acc.item(),
        "f1": test_f1,
        "cm": test_cm,
        "outputs": outputs_np,
        "targets": targets_np,
    }