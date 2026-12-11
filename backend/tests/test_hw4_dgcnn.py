"""HW4 graph construction, gradients and the classifier's checkpoint/input interfaces."""
import numpy as np
import torch
from fastapi.testclient import TestClient

from app.classification import models
from app.classification.dataset import CLASSES
from app.classification.routes import ClassificationSettings
from app.classification.training import TrainConfig, load_checkpoint, make_checkpoint
from app.main import create_app


def test_knn_per_object_excludes_self_and_handles_small_clouds():
    points = torch.tensor([[[0.], [1.], [4.]], [[8.], [0.], [3.]]])
    assert models.knn_indices(points, 1).squeeze(-1).tolist() == [[1, 0, 1], [2, 2, 1]]
    indices = models.knn_indices(points, 12)
    assert indices.shape == (2, 3, 2)
    assert not (indices == torch.arange(3)[None, :, None]).any()
    assert models.knn_indices(points[:, :1], 12).tolist() == [[[0]], [[0]]]


def test_dynamic_graph_forward_backward(monkeypatch):
    torch.manual_seed(0)
    graphs = []
    knn = models.knn_indices

    def inspect(features, k):
        indices = knn(features, k)
        graphs.append((features.shape, indices.detach().sort(dim=-1).values))
        return indices

    monkeypatch.setattr(models, "knn_indices", inspect)
    model = models.build_model("dgcnn_lite", hidden_dim=16)
    x = torch.randn(3, 48, 3, requires_grad=True)
    logits = model(x)
    assert logits.shape == (3, 10)
    assert [shape[-1] for shape, _ in graphs] == [3, 8]
    assert not torch.equal(graphs[0][1], graphs[1][1])
    torch.nn.functional.cross_entropy(logits, torch.tensor([1, 2, 3])).backward()
    for grad in [x.grad, *(p.grad for p in model.parameters())]:
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_checkpoint_reload_and_api_inputs(tmp_path):
    torch.manual_seed(0)
    run_id = "0123456789ab"
    folder = tmp_path / "runs" / run_id
    folder.mkdir(parents=True)
    config = TrainConfig(model="dgcnn_lite", hidden_dim=16)
    model = models.build_model(config.model, **config.model_kwargs()).eval()
    torch.save(make_checkpoint(model, config, list(CLASSES), {}), folder / "best.pt")
    reloaded, checkpoint = load_checkpoint(folder / "best.pt")
    x = torch.randn(2, 64, 3)
    with torch.no_grad():
        torch.testing.assert_close(model(x), reloaded(x))
    assert checkpoint["model_config"]["k"] == models.DGCNN_K
    settings = ClassificationSettings(runs_dir=folder.parent, data_dir=tmp_path, allow_download=False)
    base = "/api/classification"
    with TestClient(create_app(tmp_path / "test.sqlite3", settings)) as client:
        entry = client.get(base + "/samples").json()["samples"][0]
        model_id = "run-" + run_id
        sample = client.post(base + "/predict/sample", json={"sample_id": entry["id"], "model_id": model_id})
        upload = client.post(base + "/predict/upload", params={"model_id": model_id, "filename": entry["file"]},
                             content=(settings.samples_dir / entry["file"]).read_bytes())
    assert sample.status_code == upload.status_code == 200
    result = sample.json()
    assert result["model"]["architecture"] == "dgcnn_lite"
    assert len(result["top_k"]) == 3 and len(result["probabilities"]) == 10
    assert np.isclose(sum(result["probabilities"].values()), 1)
    assert upload.json()["probabilities"] == result["probabilities"]
