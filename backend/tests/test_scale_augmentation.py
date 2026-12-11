import torch

from app.classification import dataset, training
from classification_fixtures import write_fixture_dataset


def test_scale_modes_preserve_the_legacy_random_stream():
    points = torch.tensor([[[0., 0., 0.], [2., 3., 5.]]]).repeat(3, 1, 1)
    reference = torch.Generator().manual_seed(17)
    scales = torch.empty(3, 1, 3).uniform_(0.8, 1.25, generator=reference)
    shifts = torch.empty(3, 1, 3).uniform_(-0.1, 0.1, generator=reference)
    jitter = (torch.randn(points.shape, generator=reference) * 0.01).clamp(-0.03, 0.03)
    for kwargs in ({}, {"scale_mode": "anisotropic"}, {"scale_mode": "isotropic"}):
        generator = torch.Generator().manual_seed(17)
        result = training.augment(points, generator, **kwargs)
        factors = scales[..., :1] if kwargs.get("scale_mode") == "isotropic" else scales
        assert torch.equal(result, points * factors + shifts + jitter)
        assert torch.equal(reference.get_state(), generator.get_state())
        if kwargs.get("scale_mode") == "isotropic":
            scaled = result - shifts - jitter
            extents = scaled[:, 1] - scaled[:, 0]
            torch.testing.assert_close(extents / extents[:, :1], torch.tensor([[1., 1.5, 2.5]]).expand(3, -1))
            assert torch.unique(extents[:, 0]).numel() == 3


def test_validation_only_uses_cached_coordinates_in_both_modes(tmp_path, monkeypatch):
    write_fixture_dataset(tmp_path)
    data = dataset.load(tmp_path, download=False)
    expected = torch.from_numpy(data.val_points.copy())
    evaluate = training.evaluate
    observed = []

    def check(model, x, y, classes):
        observed.append(x.clone())
        return evaluate(model, x, y, classes)

    monkeypatch.setattr(training, "evaluate", check)
    for mode in ("anisotropic", "isotropic"):
        config = training.TrainConfig(model="shallow", device="cpu", hidden_dim=8, epochs=1, scale_mode=mode)
        training.train(config, data, evaluate_test=False)
    assert len(observed) == 2
    assert all(torch.equal(x, expected) for x in observed)
