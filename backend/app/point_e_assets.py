"""Point-E jobs and candidate-scoped artifacts, served by the existing FastAPI app."""
import json
import logging
import os
import secrets
import shutil
import subprocess
import threading
import time
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .classification.inference import ModelRegistry, PlyGeometry, preprocess

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "assets/point-e/desk"
SAVED_DEMOS = (DEMO, ROOT / "assets/point-e/chair")
logger = logging.getLogger(__name__)


class Prompt(BaseModel):
    prompt: str = Field(min_length=1, max_length=300)


def classify(folder: Path, registry: ModelRegistry):
    predictions = []
    for i in (1, 2, 3):
        with np.load(folder / f"{i}.npz", allow_pickle=False) as data:
            xyz = data["coords"]
            if xyz.shape != (4096, 3):
                raise ValueError("Expected a complete 4,096-point Point-E candidate")
            points, _ = preprocess(PlyGeometry(xyz, None, "Point-E"))
        predictions.append(registry.predict("depth_fusion", points))
    return predictions


def create_asset_router(registry: ModelRegistry):
    api = APIRouter(prefix="/api/assets")
    home = Path(os.environ["POINT_E_HOME"]) if os.environ.get("POINT_E_HOME") else None
    store = home/"jobs" if home else None
    slot = threading.Lock()
    instance = uuid4().hex

    def read(folder):
        return json.loads((folder/"state.json").read_text())

    def write(folder, state):
        tmp = folder/"state.tmp"
        tmp.write_text(json.dumps(state,ensure_ascii=False))
        tmp.replace(folder/"state.json")

    def locate(job):
        if store and (store/str(job)/"state.json").is_file():
            return store/str(job)
        for saved in SAVED_DEMOS:
            if (saved/"state.json").is_file() and read(saved)["id"] == str(job):
                return saved
        raise HTTPException(404,"Asset session not found")

    def current(folder):
        state = read(folder)
        if state.get("instance") != instance:
            for item in [state, *(c["mesh"] for c in state["candidates"])]:
                if item["status"]=="running":
                    item.update(status="failed",error="Server restarted. Please retry.")
        return state

    def acquire():
        if not home or not (home/"env/bin/python").is_file():
            raise HTTPException(503,"Live generation needs the Point-E GPU app allocation.")
        if not slot.acquire(blocking=False):
            raise HTTPException(409,"The GPU is processing another request. Please retry shortly.")

    def execute(folder, state, index=None):
        target = state if index is None else state["candidates"][index-1]["mesh"]
        started = time.monotonic()
        try:
            assert home
            args=[str(home/"env/bin/python"),str(ROOT/"scripts/hw4/point_e/worker.py"),
                  "generate" if index is None else "mesh",str(folder),str(home/"weights")]
            if index is not None:
                args.extend(("--candidate",str(index)))
            env={**os.environ,"PYTHONPATH":os.pathsep.join(map(str,(home/"point-e",home/"CLIP")))}
            result={}
            with (folder/"worker.log").open("a") as log, subprocess.Popen(args,env=env,stdout=subprocess.PIPE,
                    stderr=log,text=True) as process:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    event=json.loads(line)
                    if "progress" in event:
                        target["progress"]=event["progress"]
                        write(folder,state)
                    else:
                        result.update(event)
                if process.wait()!=0:
                    raise RuntimeError("Point-E inference failed. Retry or check the allocation's worker log.")
            if index is None:
                target["progress"]="Classifying three candidates"
                write(folder,state)
                predictions=classify(folder, registry)
                state["candidates"]=[dict(number=n,seed=seed,prediction=pred["predicted_class"],
                                          probabilities=pred["probabilities"],points=4096,mesh={"status":"none"})
                                     for n,(seed,pred) in enumerate(zip(state["seeds"],predictions,strict=True),1)]
            else:
                target.update(vertices=result["vertices"],faces=result["faces"],input_points=result["input_points"])
            target.update(status="ready",seconds=round(time.monotonic()-started,3),progress="Ready")
        except Exception as exc:
            logger.exception("Point-E job %s candidate %s",state["id"],index)
            target.update(status="failed",error=str(exc)[:350],progress="Failed")
        finally:
            try:
                write(folder,state)
            finally:
                slot.release()

    @api.post("",status_code=202)
    def generate(payload: Prompt):
        prompt=payload.prompt.strip()
        if not prompt:
            raise HTTPException(422,"Enter a description.")
        acquire()
        try:
            job=str(uuid4())
            folder=store/job
            folder.mkdir(parents=True)
            state=dict(id=job,prompt=prompt,status="running",progress="Starting Point-E",
                       seeds=secrets.SystemRandom().sample(range(2**31),3),candidates=[],instance=instance)
            write(folder,state)
            threading.Thread(target=execute,args=(folder,state),daemon=True).start()
            return {"id":job}
        except Exception:
            slot.release()
            raise

    @api.get("/demo")
    def demo():
        if not (DEMO/"state.json").is_file():
            raise HTTPException(404,"Saved desk demo is not installed.")
        saved=read(DEMO)
        return current(locate(saved["id"]))

    @api.get("/{job}")
    def status(job: UUID):
        return current(locate(job))

    @api.post("/{job}/{index}/mesh",status_code=202)
    def mesh(job: UUID,index: int):
        folder=locate(job)
        state=current(folder)
        if index not in (1,2,3) or state["status"]!="ready":
            raise HTTPException(409,"Choose a completed candidate first.")
        if state["candidates"][index-1]["mesh"]["status"] in ("ready","running"):
            return {"id":str(job)}
        acquire()
        try:
            if folder in SAVED_DEMOS:
                dest=store/str(job)
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copytree(folder,dest)
                folder=dest
            state=current(folder)
            state["instance"]=instance
            state["candidates"][index-1]["mesh"]={"status":"running","progress":"Loading SDF model"}
            write(folder,state)
            threading.Thread(target=execute,args=(folder,state,index),daemon=True).start()
            return {"id":str(job)}
        except Exception:
            slot.release()
            raise

    @api.get("/{job}/{index}/{kind}")
    def file(job: UUID,index: int,kind: str):
        if index not in (1,2,3) or kind not in ("cloud","mesh","thumbnail"):
            raise HTTPException(404)
        folder=locate(job)
        suffix={"cloud":".ply","mesh":"-mesh.ply","thumbnail":".png"}[kind]
        path=folder/f"{index}{suffix}"
        if not path.is_file():
            raise HTTPException(404,"Artifact not ready.")
        filename=f"point-e-{job}-candidate-{index}-{kind}{path.suffix}"
        return FileResponse(path,media_type="image/png" if kind=="thumbnail" else "application/octet-stream",
                            filename=filename,content_disposition_type="inline" if kind=="thumbnail" else "attachment")

    return api

