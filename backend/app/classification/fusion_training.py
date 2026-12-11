"""Depth-fusion stage shared by the HW4 experiment and interactive training."""
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from . import dataset
from .dataset import CLASSES, sha256_file
from .depth_fusion import DepthFusion
from .training import TrainingCancelled, augment, load_checkpoint, resolve_device


@torch.inference_mode()
def validation(model, points, batch_size):
    model.eval()
    logits = torch.cat([model(x) for x in points.split(batch_size)]).cpu()
    assert torch.isfinite(logits).all()
    return logits


def metrics(logits, truth, baseline):
    pred = logits.argmax(1)
    hit, old_hit = pred == truth, baseline == truth
    fixed = int((hit & ~old_hit).sum())
    lost = int((old_hit & ~hit).sum())
    correct = int(hit.sum())
    assert correct == int(old_hit.sum()) + fixed - lost
    return dict(correct=correct, accuracy=correct / len(truth), loss=F.cross_entropy(logits,truth).item(),
                fixed=fixed, lost=lost)


def train_stage(name, model, config, data, device, generator, baseline, out, *,
                progress=None, should_stop=lambda: False, checkpoint_name=None):
    settings = config[name]
    joint = name == "joint"
    model.e0.requires_grad_(joint)
    new_params = [p for key,p in model.named_parameters() if not key.startswith("e0.")]
    groups = [dict(params=new_params, lr=settings["branch_lr"])]
    if joint:
        groups.append(dict(params=model.e0.parameters(), lr=settings["e0_lr"]))
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    epochs = settings["epochs"]
    ratio = config["min_lr_ratio"]
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer,lambda e: ratio+(1-ratio)*(1+math.cos(math.pi*e/epochs))/2)
    best_key = None
    path = out / (checkpoint_name or (name + "-best.pt"))
    if not joint:
        e0_before = {k:v.detach().cpu().clone() for k,v in model.e0.state_dict().items()}
    for epoch in range(1,epochs+1):
        model.train()
        model.e0.train(joint)  # Frozen BatchNorm buffers and dropout stay in eval.
        order = torch.randperm(len(data["train_y"]),generator=generator)
        loss_sum = torch.zeros((),device=device)
        train_correct = torch.zeros((), dtype=torch.long, device=device)
        lrs = [g["lr"] for g in optimizer.param_groups]
        for indices in order.split(config["batch_size"]):
            if should_stop():
                raise TrainingCancelled()
            # Both branches receive exactly this tensor; projection takes place in forward.
            xyz = augment(data["train_x"][indices],generator).to(device)
            y = data["train_y"][indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xyz)
            loss = F.cross_entropy(logits,y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach()*len(y)
            train_correct += (logits.detach().argmax(1) == y).sum()
        schedule.step()
        val = validation(model,data["val_device"],config["validation_batch_size"])
        stats = metrics(val,data["val_y"],baseline)
        train_loss = loss_sum.item()/len(order)
        assert math.isfinite(train_loss) and math.isfinite(stats["loss"])
        key = (stats["correct"],-stats["loss"])
        if best_key is None or key>best_key:
            best_key = key
            payload=dict(model="depth_fusion",state_dict=model.state_dict(),stage=name,epoch=epoch,
                         seed=data["seed"],classes=list(CLASSES),e0_model_config=data["e0_config"],
                         e0_sha256=data["e0_sha256"],config=config,validation=stats)
            tmp=path.with_suffix(".partial")
            torch.save(payload,tmp)
            tmp.replace(path)
        with (out/"history.jsonl").open("a") as handle:
            handle.write(json.dumps(dict(stage=name,epoch=epoch,train_loss=train_loss,lr=lrs,**stats))+"\n")
        if progress is not None:
            progress(dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_correct.item()/len(order),
                          val_accuracy=stats["accuracy"], val_loss=stats["loss"], learning_rate=lrs[0]))
        print(f"{name} {epoch}/{epochs}, val {stats['correct']}/{len(data['val_y'])} CE {stats['loss']:.5f}, best {best_key[0]}",flush=True)
    if not joint:
        assert all(torch.equal(e0_before[k],v.cpu()) for k,v in model.e0.state_dict().items())
    saved = torch.load(path,map_location=device,weights_only=True)
    model.load_state_dict(saved["state_dict"],strict=True)
    val = validation(model,data["val_device"],config["validation_batch_size"])
    result = metrics(val,data["val_y"],baseline)
    assert result == saved["validation"]
    return dict(**result,epoch=saved["epoch"],checkpoint=str(path),sha256=sha256_file(path)),val.argmax(1)


def load_training_pool(data_dir):
    """Read only training-pool XYZ, labels and the archived train/validation indices."""
    path = dataset.cache_path(data_dir)
    if not path.is_file():
        raise dataset.DatasetError(f"Expected the prepared ModelNet10 training cache at {path}.")
    with np.load(path, allow_pickle=False) as cache:
        xyz, labels = cache["train_points"], cache["train_labels"]
        train, val = cache["train_index"], cache["val_index"]
        meta = json.loads(str(cache["meta"]))
    expected = dataset.stratified_split(labels)
    if (meta["classes"] != list(CLASSES) or meta["split_seed"] != 0 or xyz.shape != (3991, 1024, 3)
            or not np.array_equal(train, expected[0]) or not np.array_equal(val, expected[1])):
        raise ValueError("The cached ModelNet10 inputs or validation split differ from the HW4 protocol.")
    return dict(train_x=torch.from_numpy(xyz[train]), train_y=torch.from_numpy(labels[train]).long(),
                val_x=torch.from_numpy(xyz[val]), val_y=torch.from_numpy(labels[val]).long())


def fit_frozen(request, bundle, data_dir, out, progress, should_stop, phase):
    config = json.loads((bundle / "config.json").read_text())
    e0_path = bundle / "e0-seed0.pt"
    if sha256_file(e0_path) != config["e0_sha256"]:
        raise ValueError("The starting checkpoint does not match the seed-0 HW3 E0 weights.")
    torch.manual_seed(request.seed)
    e0, checkpoint = load_checkpoint(e0_path)
    if (checkpoint["model"] != "mini_pointnet" or checkpoint["train_config"]["seed"] != 0
            or checkpoint["classes"] != list(CLASSES)):
        raise ValueError("Incompatible HW3 E0 configuration or class order.")
    config["batch_size"] = request.batch_size
    config["frozen"] = dict(epochs=request.epochs, branch_lr=request.learning_rate)
    data = load_training_pool(data_dir)
    if should_stop():
        raise TrainingCancelled()
    device = resolve_device(request.device)
    model = DepthFusion(e0, config).to(device)
    data.update(seed=request.seed, e0_config=checkpoint["model_config"], e0_sha256=config["e0_sha256"],
                val_device=data["val_x"].to(device))
    generator = torch.Generator().manual_seed(request.seed)
    phase("training frozen E0 + nearest-depth views")
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
        baseline = validation(model.e0, data["val_device"], config["validation_batch_size"]).argmax(1)
        result, _ = train_stage("frozen", model, config, data, device, generator, baseline, out,
                                progress=progress, should_stop=should_stop, checkpoint_name="best.pt")
    return dict(model="depth_fusion", best_epoch=result["epoch"], best_val_accuracy=result["accuracy"],
                parameters=sum(p.numel() for p in model.parameters()), test_accuracy=None, test_error=None,
                validation_correct=result["correct"], validation_loss=result["loss"],
                starting_checkpoint=str(e0_path), starting_checkpoint_sha256=config["e0_sha256"])
