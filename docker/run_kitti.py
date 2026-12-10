"""Run EagerMOT on KITTI tracking (training split = val sequences) without editing tracked files.

Injects a replacement for configs/local_variables.py (data/work paths, SPLIT='training')
before any repo module is imported, adapts the MOTSFusion RRC segmentations once
(what adapt_kitti_motsfusion_input.py does; that script is missing its imports upstream),
then calls run_tracking.perform_tracking_with_params with the paper's KITTI_BEST_PARAMS
and det_source=POINTGNN_T3, seg_source=TRACKING_BEST (exactly run_on_kitti()).

Usage: python docker/run_kitti.py <seq> [<seq> ...]
"""
import os
import sys
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

lv = types.ModuleType('configs.local_variables')
lv.MOUNT_PATH = ''  # inputs/utils.py then reads detections from /storage/...
lv.SPLIT = 'training'
lv.KITTI_WORK_DIR = '/storage/work/kitti'
lv.KITTI_DATA_DIR = '/storage/kitti'
lv.NUSCENES_WORK_DIR = '/storage/work/nuscenes'
lv.NUSCENES_DATA_DIR = '/storage/nuscenes'
sys.modules['configs.local_variables'] = lv

import inputs.adapt_input as adapt_input  # noqa: E402
import inputs.utils as input_utils  # noqa: E402
import dataset_classes.kitti.mot_kitti as mot_kitti  # noqa: E402
import run_tracking  # noqa: E402
from configs.params import KITTI_BEST_PARAMS  # noqa: E402

seqs = sys.argv[1:]

for s in seqs:
    stamp = os.path.join(input_utils.seg_motsfusion_rrc_dir(s), '.adapted')
    if not os.path.isfile(stamp):
        print(f'[demo] adapting MOTSFusion RRC segmentations for {s}')
        adapt_input.add_detection_info_to_motsfusion_rrc_segmentations(s)
        open(stamp, 'w').close()

dataset = mot_kitti.MOTDatasetKITTI(work_dir=lv.KITTI_WORK_DIR,
                                    det_source=input_utils.POINTGNN_T3,
                                    seg_source=input_utils.TRACKING_BEST)
run_info = run_tracking.perform_tracking_with_params(dataset, KITTI_BEST_PARAMS, seqs, [])
print(f'[demo] MOT_3D_DIR={run_info["mot_3d_file"]}')
print(f'[demo] MOT_2D_DIR={run_info["mot_2d_from_3d_file"]}')
