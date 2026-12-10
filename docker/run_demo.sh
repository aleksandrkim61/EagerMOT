#!/usr/bin/env bash
# Headless EagerMOT demo: fetch data (if missing) -> track KITTI val sequences -> TrackEval.
# Prints "[demo] RESULT: PASS|FAIL" and exits 0|1.
set -uo pipefail
cd /opt/EagerMOT
SEQS="${DEMO_SEQS:-0006 0010 0014 0016 0018}"
MIN_HOTA="${DEMO_MIN_HOTA_CAR:-60}"
LOG=/tmp/eagermot_demo.log

fail() { echo "[demo] $*"; echo "[demo] RESULT: FAIL"; exit 1; }

DEMO_SEQS="$SEQS" bash docker/fetch_data.sh || fail "data download failed"

# fresh results each run (run_tracking skips sequences that already have result files)
rm -rf /storage/work/kitti/training/pointgnn_t3_rrc_trackrcnn

python docker/run_kitti.py $SEQS 2>&1 | tee $LOG
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "tracking crashed"

DIR2D=$(sed -n 's/^\[demo\] MOT_2D_DIR=//p' $LOG)
DIR3D=$(sed -n 's/^\[demo\] MOT_3D_DIR=//p' $LOG)
for s in $SEQS; do
  n3=$(wc -l < "$DIR3D/$s.txt"); n2=$(wc -l < "$DIR2D/$s.txt")
  echo "[demo] seq $s: $n3 3D track boxes, $n2 2D-projected track boxes"
done
echo "[demo] sample 3D output ($DIR3D):"; head -3 "$DIR3D/${SEQS%% *}.txt"

python docker/eval_kitti.py "$DIR2D" /storage/kitti/training /tmp/eagermot_eval $SEQS 2>&1 | tee -a $LOG \
  | grep -E "^\[eval\]|Error|Traceback" || true
HOTA_CAR=$(sed -n 's/^\[eval\] car HOTA=\([0-9.]*\).*/\1/p' $LOG)
[ -n "$HOTA_CAR" ] || fail "evaluation failed"
FPS=$(sed -n 's/^Tracking-fusion framerate: //p' $LOG)
echo "[demo] sequences: $SEQS; tracking+fusion speed: $FPS"
if python -c "import sys; sys.exit(0 if float('$HOTA_CAR') >= float('$MIN_HOTA') else 1)"; then
  echo "[demo] car HOTA $HOTA_CAR >= $MIN_HOTA"
  echo "[demo] RESULT: PASS"; exit 0
fi
fail "car HOTA $HOTA_CAR < $MIN_HOTA"
