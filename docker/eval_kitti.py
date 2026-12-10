"""Evaluate EagerMOT KITTI 2D-projected tracks with TrackEval (HOTA / CLEAR / Identity).

Usage: python eval_kitti.py <tracker_results_dir> <kitti_training_dir> <out_dir> <seq> [<seq> ...]
Builds a TrackEval-style GT folder (label_02 + seqmap) for the requested sequences only and
prints a summary line per class: "[eval] <class> HOTA=.. MOTA=.. IDF1=.. IDSW=..".
"""
import os
import shutil
import sys

sys.path.insert(0, '/opt/TrackEval')
import trackeval  # noqa: E402

res_dir, kitti_dir, out, seqs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
gt = os.path.join(out, 'gt')
trk = os.path.join(out, 'trackers')
shutil.rmtree(out, ignore_errors=True)
os.makedirs(os.path.join(gt, 'label_02'))
os.makedirs(os.path.join(trk, 'EagerMOT', 'data'))
with open(os.path.join(gt, 'evaluate_tracking.seqmap.training'), 'w') as f:
    for s in seqs:
        n = len([p for p in os.listdir(os.path.join(kitti_dir, 'image_02', s)) if p.endswith('.png')])
        f.write(f'{s} empty 000000 {n:06d}\n')
        shutil.copy(os.path.join(kitti_dir, 'label_02', f'{s}.txt'), os.path.join(gt, 'label_02'))
        shutil.copy(os.path.join(res_dir, f'{s}.txt'), os.path.join(trk, 'EagerMOT', 'data'))

eval_cfg = trackeval.Evaluator.get_default_eval_config()
eval_cfg.update({'USE_PARALLEL': False, 'PRINT_CONFIG': False, 'PRINT_ONLY_COMBINED': True,
                 'OUTPUT_DETAILED': False, 'PLOT_CURVES': False, 'TIME_PROGRESS': False})
ds_cfg = trackeval.datasets.Kitti2DBox.get_default_dataset_config()
ds_cfg.update({'GT_FOLDER': gt, 'TRACKERS_FOLDER': trk, 'OUTPUT_FOLDER': os.path.join(out, 'eval'),
               'TRACKERS_TO_EVAL': ['EagerMOT'], 'SPLIT_TO_EVAL': 'training',
               'CLASSES_TO_EVAL': ['car', 'pedestrian'], 'PRINT_CONFIG': False})
evaluator = trackeval.Evaluator(eval_cfg)
metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
res, _ = evaluator.evaluate([trackeval.datasets.Kitti2DBox(ds_cfg)], metrics)
r = res['Kitti2DBox']['EagerMOT']['COMBINED_SEQ']
for cls in ['car', 'pedestrian']:
    c = r[cls]
    print(f"[eval] {cls} HOTA={100 * c['HOTA']['HOTA'].mean():.2f} DetA={100 * c['HOTA']['DetA'].mean():.2f} "
          f"AssA={100 * c['HOTA']['AssA'].mean():.2f} MOTA={100 * c['CLEAR']['MOTA']:.2f} "
          f"IDF1={100 * c['Identity']['IDF1']:.2f} IDSW={int(c['CLEAR']['IDSW'])}")
