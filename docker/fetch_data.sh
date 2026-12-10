#!/usr/bin/env bash
# Download the minimal KITTI tracking subset + released detections EagerMOT needs into /storage.
# Idempotent: each step is skipped when its output already exists.
#   /storage/kitti/{training,testing}/image_02/<seq>/*.png, training/{calib,label_02}/<seq>.txt
#   /storage/pointgnn/training/...                 (EagerMOT drive: PointGNN 3D detections)
#   /storage/work/kitti/training/ego_motion/*.npy   (EagerMOT drive: ego-motion)
#   /storage/detections_segmentations_RRC_BB2SegNet/training/{detections,segmentations}  (MOTSFusion drive)
#   /storage/trackrcnn/training/<seq>.txt           (RWTH TrackR-CNN detections)
set -euo pipefail
S=/storage
SEQS="${DEMO_SEQS:-0006 0010 0014 0016 0018}"
DL=$S/downloads
mkdir -p "$DL" $S/kitti/training/image_02 $S/kitti/testing/image_02 $S/work/kitti/training

gd() {  # gdown <id> <out>
  [ -s "$DL/$2" ] || gdown -q "$1" -O "$DL/$2"
}

# --- KITTI calib + labels (small, official S3 mirror)
for f in calib label_2; do
  if [ ! -s "$DL/data_tracking_$f.zip" ]; then
    curl -fsSL -o "$DL/data_tracking_$f.zip" "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_$f.zip"
  fi
done
[ -d $S/kitti/training/calib ] || unzip -q -o "$DL/data_tracking_calib.zip" -d $S/kitti
[ -d $S/kitti/training/label_02 ] || unzip -q -o "$DL/data_tracking_label_2.zip" -d $S/kitti

# --- KITTI left images, only the requested sequences (HTTP range requests into the 15 GB zip)
python - "$S/kitti" $SEQS <<'EOF'
import os, sys
from remotezip import RemoteZip
root, seqs = sys.argv[1], sys.argv[2:]
todo = [s for s in seqs if not os.path.isfile(os.path.join(root, 'training', 'image_02', s, '.complete'))]
if todo:
    with RemoteZip('https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_image_2.zip') as z:
        for s in todo:
            names = [i.filename for i in z.infolist()
                     if i.filename.startswith(f'training/image_02/{s}/') and i.filename.endswith('.png')]
            print(f'[fetch] KITTI training/image_02/{s}: {len(names)} frames', flush=True)
            for n in names:
                z.extract(n, root)
            open(os.path.join(root, 'training', 'image_02', s, '.complete'), 'w').close()
EOF

# --- EagerMOT released data (Google Drive folder 1MpAa9YErhAZNEJjIrC4Ky21YfNj2jatM)
gd 1zJqQHN6i1PGiqpLKNd5GxxGXhAyfzawl pointgnn.zip
gd 1F7A1vd3forSMQO9VUYrqZ8y7SSXlck3H ego_motion.zip
[ -d $S/pointgnn/training ] || unzip -q -o "$DL/pointgnn.zip" -d $S
[ -d $S/work/kitti/training/ego_motion ] || unzip -q -o "$DL/ego_motion.zip" -d $S/work/kitti/training

# --- MOTSFusion train/val RRC detections + BB2SegNet segmentations (MOTSFusion README)
gd 194Yj_L9_cc5Yio-Khk6DGFOUQ6RS7PvV detections_segmentations_RRC_BB2SegNet.zip
R=$S/detections_segmentations_RRC_BB2SegNet/training
[ -d $R/segmentations ] || { mkdir -p $R && unzip -q -o "$DL/detections_segmentations_RRC_BB2SegNet.zip" -d $R; }

# --- TrackR-CNN detections (RWTH KITTI MOTS page)
if [ ! -d $S/trackrcnn/training ]; then
  [ -s "$DL/trackrcnn_detections.zip" ] || curl -fsSL -o "$DL/trackrcnn_detections.zip" \
      https://www.vision.rwth-aachen.de/media/resource_files/trackrcnn_detections.zip
  mkdir -p $S/trackrcnn && unzip -q -o "$DL/trackrcnn_detections.zip" -d $S/trackrcnn
  mv $S/trackrcnn/trackrcnn_detections $S/trackrcnn/training
fi
echo "[fetch] data ready in $S"
