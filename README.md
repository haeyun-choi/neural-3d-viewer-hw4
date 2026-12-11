# DS 7400 HW4 · Text to 3D

Generate three colored point clouds from a description, inspect the classifier’s prediction for each, and export the selected candidate as a triangle mesh. The saved chair opens on a CPU with its original candidates and finished mesh.

## Open the saved chair on CPU

Use a Linux x86-64 computer with Git, Bash, curl, [uv](https://docs.astral.sh/uv/getting-started/installation/), Node.js 22.13+ with npm, and a WebGL2 browser. Installation needs internet access. The trained classifiers and saved scenes are included in the checkout.

```bash
git clone https://github.com/haeyun-choi/neural-3d-viewer-hw4.git
cd neural-3d-viewer-hw4
bash scripts/start-demo.sh
```

1. Open **[the saved chair in your browser](http://127.0.0.1:5173/?demo=chair#asset-studio)**. The prompt was **a wooden chair with a backrest**. You should see three candidate cards, each classified as chair.
2. Click **Candidate 1**, **Candidate 3**, then **Candidate 2**. Each click shows that candidate’s 4,096-point cloud. Drag to rotate and scroll to zoom.
3. With candidate 2 selected, click **Mesh**. The saved surface has **6,224 vertices and 12,448 triangles**. Try **Play turntable**, then **Pause turntable**.
4. Click **Download mesh**. To inspect the export, choose **Open PLY file** and select the downloaded `…-candidate-2-mesh.ply`. Its triangle faces should render again.

Leave the terminal running while using the app; press Ctrl+C to stop it. The script sets up Python 3.12 in `.venv`, installs the CPU backend and frontend dependencies, and starts the loopback API and viewer. To use different ports, run `HW4_PORT=5175 HW4_API_PORT=8001 bash scripts/start-demo.sh` and open the URL it prints. The CPU replay works without UVA access, GitHub login, a ModelNet10 download or any Point-E weights.

Under **Classify an object**, choose the bundled `chair_0940` and click **Show sample → Predict**, or upload `assets/point-e/chair/2.ply`. The default classifier is frozen Mini-PointNet E0 with three-view nearest-depth fusion. The sample menu includes a seed-0 correction (`desk_0201`, sofa → desk) and a new error (`dresser_0202`, dresser → night stand).

## Generate fresh candidates with a GPU

Use Linux, one visible NVIDIA GPU, a CUDA-12.1-compatible driver, Git, curl, sha256sum and uv. The measured configuration was an RTX 3090 with 24 GiB VRAM. Allow about 20 GB of free space for the installer cache, CUDA environment, model weights and outputs. Stop the CPU launcher with Ctrl+C, then from the checkout:

```bash
export POINT_E_HOME="$PWD/.point-e"
bash scripts/hw4/point_e/setup.sh
export CUDA_VISIBLE_DEVICES=0
"$POINT_E_HOME/env/bin/python" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
bash scripts/start-demo.sh
```

Open the viewer, enter a prompt in **Text to 3D**, and click **Generate**. Three random seeds produce three candidates. Select any card and click **Create mesh**. The classifier sees 1,024 XYZ points per candidate. Point-E’s SDF model takes all 4,096 original points, and marching cubes extracts a surface on a 64³ grid. The saved chair took 66 seconds to generate and 7 seconds to mesh in the browser on the measured GPU. Live times and geometry vary.

The setup downloads pinned upstream Point-E and CLIP implementations and verifies all four pretrained weight files. Its Python 3.10 worker environment is separate from the app environment. New generations are stored under `$POINT_E_HOME/jobs/`. [Point-E implementation](https://github.com/openai/point-e) · [Setup and checksums](scripts/hw4/point_e/weights.sha256)

## ModelNet10 classification and evaluation

HW3 pooling changes left tables and desks confused. We tested whether a CNN could learn spatial arrangements from front, side and top depth views of the **same 1,024 points**. During training, both branches see the same augmented cloud. The CNN encodes occupancy and nearest depth in three 32 × 32 views and corrects frozen E0’s ten class scores. We selected fusion on validation before evaluating the HW4 models on the official test set.

| Model | Mean validation accuracy | Mean official test accuracy |
|---|---:|---:|
| Mini-PointNet E0 | 97.70% | 92.77% |
| Lightweight DGCNN, original axis-wise scaling | 97.28% | 92.77% |
| Frozen E0 + three-view nearest-depth fusion | 97.83% | 92.51% |

The training split contained 3,193 objects. The three-seed means use the same 798 validation and 908 official test objects across seeds 0, 1 and 2. DGCNN matched E0’s mean test accuracy with 16.3% fewer parameters (63,882 versus 76,362). The deployed **seed-0** fusion model scored 782/798 on validation and 846/908 on the official test. Seed-0 E0 scored 850/908 on the same test objects. Fusion corrected four E0 errors and introduced eight.

- [Model definitions](backend/app/classification/models.py), [depth projections and fusion](backend/app/classification/depth_fusion.py), and [deployed classifier weights](backend/models/modelnet10/).
- [Nine validation-selected checkpoints, SHA-256 hashes, class order, and per-seed counts](evaluation/checkpoints.json) and [official test summary](evaluation/official-test.csv).
- [Seed-0 E0 and fusion predictions](evaluation/official-seed0-e0-fusion.csv) and [additional official per-object predictions](evaluation/official-additional-predictions.csv). E0 seeds 1 and 2 were verified from archived test metrics.
- The small [bundled examples](backend/samples/modelnet10/) contain the classifier’s normalized points. The complete dataset is available from [Princeton ModelNet](https://modelnet.cs.princeton.edu/) for academic use.

The web client uses React and Three.js. FastAPI serves the classifiers, generated assets and candidate-specific mesh downloads. Point-E and CLIP supply pretrained generation components. E0, DGCNN and the fusion branch were trained on the course ModelNet10 split.
