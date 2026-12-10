# EagerMOT (ICRA 2021) - 3D multi-object tracking via 2D/3D sensor fusion, CPU only.
#
# Build:
#   docker build --progress=plain -t osrr/aleksandrkim61__eagermot:demo .
#
# Run the demo (downloads ~1.2 GB on first run into the mounted /storage volume:
# KITTI tracking calib + labels + left images of a few val sequences (HTTP range
# requests into the official 15 GB zip), released PointGNN 3D detections, ego-motion,
# MOTSFusion RRC and TrackR-CNN 2D detections; then runs EagerMOT with the paper's
# KITTI_BEST_PARAMS and evaluates HOTA/CLEAR with TrackEval):
#   mkdir -p $HOME/eagermot_storage
#   docker run --rm --name osrr_eagermot -v $HOME/eagermot_storage:/storage \
#       osrr/aleksandrkim61__eagermot:demo
#
# Environment variables:
#   DEMO_SEQS  ["0006 0010 0014 0016 0018"]  KITTI training (val split) sequences to run
#   DEMO_MIN_HOTA_CAR [60]  PASS threshold on the car HOTA of the 2D-projected tracks
#
# Prints "[demo] RESULT: PASS|FAIL" at the end (exit code 0|1).
FROM python:3.7-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 unzip git ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# Pins from requirements_pip.txt (era: 2020/2021, Python 3.7) plus what the code imports
# but the requirements file omits (ujson, matplotlib, imageio).
RUN pip install --upgrade "pip<24" "setuptools<60" wheel \
    && pip install filterpy==1.4.5 glob2==0.6 more-itertools==7.2.0 numba==0.46.0 \
        llvmlite==0.30.0 numpy==1.17.2 opencv-python==4.4.0.42 Pillow==6.2.0 \
        pyquaternion==0.9.5 scipy==1.2.0 Shapely==1.7.0 \
        ujson==4.0.2 matplotlib==3.3.4 imageio==2.9.0 \
    && pip install nuscenes-devkit==1.1.0 --no-deps \
    && pip install cachetools descartes fire tqdm "motmetrics==1.1.3" "pandas<1.2" "scikit-learn==0.23.2" \
    && pip install open3d==0.13.0 --no-deps && pip install addict pyyaml \
    && pip install gdown==4.7.1 remotezip==0.12.1

# TrackEval (official HOTA/CLEAR/Identity implementation, used by the KITTI benchmark)
RUN git clone https://github.com/JonathonLuiten/TrackEval.git /opt/TrackEval \
    && cd /opt/TrackEval && git checkout 12c8791b303e0a0b50f753af204249e622d0281a

COPY . /opt/EagerMOT
WORKDIR /opt/EagerMOT
RUN chmod +x docker/*.sh

CMD ["/opt/EagerMOT/docker/run_demo.sh"]
