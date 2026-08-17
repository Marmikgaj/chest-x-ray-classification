import pytest

torch = pytest.importorskip("torch")

from utils import decode_target, encode_label


def test_encode_label_produces_multihot_vector():
    classes = ["Normal", "Pneumonia", "COVID"]
    label = encode_label(["Pneumonia", "COVID"], classes)
    assert label.tolist() == [0.0, 1.0, 1.0]


def test_decode_target_returns_matching_classes():
    classes = ["Normal", "Pneumonia", "COVID"]
    target = torch.tensor([0.0, 1.0, 1.0])
    assert decode_target(classes, target) == "Pneumonia COVID"


def test_decode_target_respects_threshold():
    classes = ["A", "B", "C"]
    target = torch.tensor([0.4, 0.6, 0.9])
    assert decode_target(classes, target, threshold=0.5) == "B C"
    assert decode_target(classes, target, threshold=0.9) == "C"


def test_encode_decode_round_trip():
    classes = ["Normal", "Pneumonia"]
    label = ["Pneumonia"]
    target = encode_label(label, classes)
    assert decode_target(classes, target) == "Pneumonia"