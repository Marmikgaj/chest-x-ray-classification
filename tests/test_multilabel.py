import pytest

torch = pytest.importorskip("torch")
nn = pytest.importorskip("torch.nn")

from multilabel.eval import eval_model
from multilabel.train import _threshold


class _IdentityModel(nn.Module):
    def forward(self, x):
        return x


def test_threshold_binarizes_logits():
    logits = torch.tensor([[0.6, 0.4], [0.9, 0.1]])
    preds = _threshold(logits, threshold=0.5)
    assert preds.tolist() == [[1.0, 0.0], [1.0, 0.0]]


def test_threshold_can_use_other_threshold():
    logits = torch.tensor([[0.6, 0.4]])
    assert _threshold(logits, threshold=0.7).tolist() == [[0.0, 0.0]]


def test_eval_model_scores_a_perfect_classifier():
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    inputs = targets.clone()
    loader = _make_loader(inputs, targets)

    model = _IdentityModel()
    results = eval_model(torch.device("cpu"), model, loader, is_inception=False, num_classes=2)

    assert results["acc"] == 1.0
    assert results["f1"] == 1.0


def _make_loader(inputs, targets):
    dataset = list(zip(inputs, targets))
    return torch.utils.data.DataLoader(dataset, batch_size=2)