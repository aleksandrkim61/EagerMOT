---
venue: ICRA
year: 2021
repo: aleksandrkim61__EagerMOT
url: https://github.com/aleksandrkim61/EagerMOT
commit: 2792a76
paper: "EagerMOT: 3D Multi-Object Tracking via Sensor Fusion"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/fetch_data.sh, docker/run_kitti.py, docker/eval_kitti.py, docker/run_demo.sh
base_image: python:3.7-slim-bookworm
gpu_required: "no"
data: downloaded KITTI tracking calib+labels and left images of 5 val sequences (0006,0010,0014,0016,0018; ~1 GB via HTTP range requests), released PointGNN 3D dets + ego-motion (authors' Drive), MOTSFusion RRC and TrackR-CNN 2D dets; ~1.5 GB total
demo: EagerMOT (KITTI_BEST_PARAMS, PointGNN 3D + RRC/TrackR-CNN 2D) tracks 5 KITTI val sequences (1218 frames); TrackEval HOTA/CLEAR on the 2D-projected tracks
run_command: docker build --progress=plain -t osrr/aleksandrkim61__eagermot:demo . && docker run --rm --name osrr_eagermot --user $(id -u):$(id -g) -e HOME=/tmp -v $HOME/eagermot_storage:/storage osrr/aleksandrkim61__eagermot:demo
result: success
result_detail: "5 KITTI val seqs (1218 frames) tracked at ~256 fps (fusion+tracking, CPU); TrackEval Kitti2DBox: car HOTA 82.92 / MOTA 94.28 / IDSW 5, pedestrian HOTA 52.00 / MOTA 64.64; identical on rerun"
fixes: configs/local_variables.py replaced at runtime by an injected module (SPLIT 'mini_val' is invalid for KITTI, paths point to authors' cluster); missing deps ujson/matplotlib/imageio/open3d/scikit-learn added; nuscenes-devkit and open3d installed --no-deps (pycocotools 2.0.2 no longer builds); adapt_kitti_motsfusion_input.py lacks imports, adaptation done in docker/run_kitti.py; bullseye security mirror 404s -> bookworm base; only needed image sequences fetched from the 15 GB KITTI zip with remotezip
image_size: 2.1 GB
build_minutes: 4
work_minutes: 50
date: "2026-12-04"
---

## Summary

EagerMOT replicates on CPU in Docker. The demo downloads a small KITTI tracking subset and the detections the authors released. It runs the repo's `run_on_kitti()` pipeline (PointGNN 3D + MOTSFusion-RRC/TrackR-CNN 2D, `KITTI_BEST_PARAMS`) on 5 KITTI val sequences and scores the output with TrackEval. Result on the 2D-projected tracks: car HOTA 82.9 / MOTA 94.3, pedestrian HOTA 52.0, at ~256 fps for fusion+tracking. The paper reports ~90 fps for the full pipeline.

## Repository

- Pure Python (numpy/numba/scipy/filterpy). It runs no neural network and needs no GPU. It reads precomputed detections.
- Entry point: `run_tracking.py` (`run_on_kitti()`, `run_on_nuscenes()`). Paths are set in `configs/local_variables.py` and `inputs/utils.py` (both hard-code `/storage/...`).
- KITTI inputs: `image_02` (used only for the frame list and image size), `calib`, `label_02`, ego-motion `.npy`, PointGNN 3D detections, 2D detections (MOTSFusion RRC for cars, TrackR-CNN for pedestrians = `TRACKING_BEST`).
- The repo has no evaluation code. Outputs are KITTI-format 3D track files plus 2D projections of the 3D tracks.

## Steps

1. Read the README and code. Found these problems:
   - `local_variables.py` has `SPLIT='mini_val'`, which the KITTI dataset class does not accept (it only accepts training/testing), and its paths point to the authors' cluster.
   - `adapt_kitti_motsfusion_input.py` is missing its imports (`mot_kitti`, `input_utils`).
   - `requirements_pip.txt` is missing ujson, matplotlib, imageio and open3d.
2. Data:
   - The authors' Google Drive folder downloads with gdown: pointgnn.zip 23 MB, ego_motion.zip 0.7 MB.
   - MOTSFusion train/val RRC zip: 4.4 MB.
   - RWTH `trackrcnn_detections.zip`: 76 MB.
   - KITTI calib and labels come from the official S3 mirror (2.3 MB).
   - The KITTI image zip is 15.8 GB. `remotezip` (HTTP range requests) extracts only the requested sequences, about 1 GB for 0006/0010/0014/0016/0018. There is no registration wall.
3. Dockerfile on `python:3.7-slim-bullseye`: apt failed with 404s from `debian-security` (`Failed to fetch .../unzip_6.0-26+deb11u2_amd64.deb 404`). Switched to `python:3.7-slim-bookworm`.
4. `pycocotools==2.0.2` (a nuscenes-devkit dependency) failed to build a wheel. Installed nuscenes-devkit 1.1.0 with `--no-deps` plus the dependencies that are actually imported (sklearn 0.23.2, motmetrics 1.1.3, pandas, ...).
5. `ModuleNotFoundError: No module named 'open3d'` (imported by `utils/utils_viz.py` during tracking). Added open3d 0.13.0 (`--no-deps`, plus addict/pyyaml) and libgomp1.
6. `docker/run_kitti.py` puts a replacement `configs.local_variables` module into `sys.modules` (MOUNT_PATH='', SPLIT='training', data under /storage). It adapts the RRC segmentations once (a stamp file prevents repeats) and calls `run_tracking.perform_tracking_with_params(dataset, KITTI_BEST_PARAMS, seqs)` with POINTGNN_T3 / TRACKING_BEST, exactly as `run_on_kitti()` does. No tracked file is edited.
7. `docker/eval_kitti.py` builds a TrackEval GT folder and seqmap for the chosen sequences. It evaluates the `2d_projected_3d` results with `Kitti2DBox` (HOTA, CLEAR, Identity). TrackEval is pinned to commit 12c8791.
8. First run: the download took about 10 min and passed. The second run used the cached data, took under 1 min and gave identical numbers.

## Result

```
Tracking-fusion framerate: 255.88 fps
Total instances 3D and 2D: 1323 -> 71.90%
Total instances 3D only  : 398 -> 21.63%
Total instances 2D only  : 119 -> 6.47%
[demo] seq 0006: 688 3D track boxes, 688 2D-projected track boxes
...
[demo] seq 0018: 1739 3D track boxes, 1731 2D-projected track boxes
0 1 Car 0 0 -1.000000 -1 -1 -1 -1 1.445964 1.551365 3.512635 -3.238310 1.645469 11.833640 -0.760499 94.725114
[eval] car HOTA=82.92 DetA=82.72 AssA=83.43 MOTA=94.28 IDF1=93.27 IDSW=5
[eval] pedestrian HOTA=52.00 DetA=51.91 AssA=52.24 MOTA=64.64 IDF1=76.63 IDSW=38
[demo] car HOTA 82.92 >= 60
[demo] RESULT: PASS
```

## How to reproduce

```
git clone https://github.com/aleksandrkim61/EagerMOT.git
cd EagerMOT
docker build --progress=plain -t osrr/aleksandrkim61__eagermot:demo .
mkdir -p $HOME/eagermot_storage
docker run --rm --name osrr_eagermot --user $(id -u):$(id -g) -e HOME=/tmp \
    -v $HOME/eagermot_storage:/storage osrr/aleksandrkim61__eagermot:demo
# options: -e DEMO_SEQS="0002 0006 ..." -e DEMO_MIN_HOTA_CAR=60
```

## Limitations / notes

- Only a subset is used: 5 of the 9 val sequences (1218 frames).
- The paper's Table II (KITTI val) uses 3D MOT metrics (sAMOTA etc., AB3DMOT eval). The paper's 2D results are on the test server. Neither is reproduced exactly here. The demo evaluates the 2D projections of the 3D tracks with TrackEval on a subset of val. The car HOTA of 82.9 is consistent with the paper's reported 2D car HOTA of 74.4 on test (val is usually easier).
- Raw 3D track files are written and printed, but not scored with 3D metrics.
- The data depends on Google Drive (gdown can be rate-limited) and the RWTH/KITTI servers. All downloads worked on 2026-12-04.
- NuScenes path (`run_on_nuscenes`) and Open3D visualization (`visualize.py`) were not tested. NuScenes data is far larger than 2 GB.
- CPU only. No GPU path exists or is needed.
- The harmless TrackEval warning "Error importing BURST ... pycocotools" appears in the output.
