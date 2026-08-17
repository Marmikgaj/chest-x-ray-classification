import pytest

torch = pytest.importorskip("torch")

from model import initialize_model


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        initialize_model("not_a_real_model", num_classes=3, feature_extract=False)


def test_output_head_matches_num_classes():
    model, input_size = initialize_model("resnet34", num_classes=5, feature_extract=False)
    assert input_size == 256
    assert model.fc.out_features == 5


def test_feature_extract_freezes_backbone():
    model, _ = initialize_model("efficient_net_b1", num_classes=3, feature_extract=True)
    backbone_params = list(model.features.parameters())
    assert backbone_params
    assert all(not p.requires_grad for p in backbone_params)