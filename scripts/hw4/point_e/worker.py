"""GPU inference entry point for the app. Protocol on stdout is JSON lines."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from point_e.diffusion.configs import DIFFUSION_CONFIGS, diffusion_from_config
from point_e.diffusion.sampler import PointCloudSampler
from point_e.models.configs import MODEL_CONFIGS, model_from_config
from point_e.util.point_cloud import PointCloud
from point_e.util.pc_to_mesh import marching_cubes_mesh


def progress(message):
    print(json.dumps({"progress": message}), flush=True)


def model(name, filename, weights, device):
    config = dict(MODEL_CONFIGS[name])
    if name != "sdf":
        config["cache_dir"] = str(weights)
    network = model_from_config(config, device)
    network.load_state_dict(torch.load(weights/filename, map_location="cpu", weights_only=True), strict=True)
    return network.eval()


def thumbnail(cloud, path):
    xyz = cloud.coords - (cloud.coords.min(0) + cloud.coords.max(0)) / 2
    right = xyz @ np.array([.80, .60, 0])
    up = xyz @ np.array([-.24, .32, .9165])
    depth = xyz @ np.array([.55, -.733, .40])
    scale = 0.83*192 / max(np.ptp(right), np.ptp(up), 1e-6)
    x, y = 120+(right-(right.max()+right.min())/2)*scale, 96-(up-(up.max()+up.min())/2)*scale
    rgb = np.clip(np.stack([cloud.channels[k] for k in "RGB"],1)*255,0,255).astype("uint8")
    img = Image.new("RGB",(240,192),(26,36,51))
    draw = ImageDraw.Draw(img)
    for j in np.argsort(depth):
        draw.ellipse((x[j]-1.6,y[j]-1.6,x[j]+1.6,y[j]+1.6),fill=tuple(map(int,rgb[j])))
    img.save(path)


def generate(folder, weights, device):
    record = json.loads((folder/"state.json").read_text())
    names=["base40M-textvec","upsample"]
    progress("Loading Point-E text model and upsampler")
    networks=[model(names[0],"base_40m_textvec.pt",weights,device),model(names[1],"upsample_40m.pt",weights,device)]
    sampler=PointCloudSampler(device=device, models=networks,
        diffusions=[diffusion_from_config(DIFFUSION_CONFIGS[n]) for n in names],
        num_points=[1024,3072],aux_channels=list("RGB"),guidance_scale=[3.0,0.0],
        model_kwargs_key_filter=("texts",""))
    for i,seed in enumerate(record["seeds"],1):
        torch.manual_seed(seed)
        progress(f"Candidate {i}/3 · sampling")
        for step,samples in enumerate(sampler.sample_batch_progressive(
                batch_size=1,model_kwargs={"texts":[record["prompt"]]}),1):
            if step%16==0:
                progress(f"Candidate {i}/3 · diffusion step {step}")
        pc=sampler.output_to_point_clouds(samples)[0]
        assert pc.coords.shape==(4096,3) and np.isfinite(pc.coords).all()
        pc.save(str(folder/f"{i}.npz"))
        with (folder/f"{i}.ply").open("wb") as handle:
            pc.write_ply(handle)
        thumbnail(pc,folder/f"{i}.png")


def reconstruct(folder, weights, device, candidate):
    pc=PointCloud.load(str(folder/f"{candidate}.npz"))
    assert pc.coords.shape==(4096,3) and np.isfinite(pc.coords).all()
    progress("Encoding all 4,096 points and extracting the SDF surface")
    sdf=model("sdf","sdf.pt",weights,device)
    mesh=marching_cubes_mesh(pc,sdf,batch_size=4096,grid_size=64,progress=False)
    assert np.isfinite(mesh.verts).all() and len(mesh.faces)>0
    assert mesh.faces.shape[1]==3 and mesh.faces.min()>=0 and mesh.faces.max()<len(mesh.verts)
    tmp=folder/f"{candidate}-mesh.tmp"
    with tmp.open("wb") as handle:
        mesh.write_ply(handle)
    tmp.replace(folder/f"{candidate}-mesh.ply")
    print(json.dumps({"vertices":len(mesh.verts),"faces":len(mesh.faces),"input_points":len(pc.coords)}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("generate","mesh"))
    p.add_argument("folder",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("--candidate",type=int,choices=(1,2,3))
    args=p.parse_args()
    assert torch.cuda.is_available() and torch.cuda.device_count()==1, "Expose one CUDA device (CUDA_VISIBLE_DEVICES)"
    device=torch.device("cuda")
    torch.ones(1,device=device).add_(1)
    torch.cuda.synchronize()
    with torch.inference_mode():
        if args.mode=="generate":
            generate(args.folder,args.weights,device)
        else:
            reconstruct(args.folder,args.weights,device,args.candidate)

