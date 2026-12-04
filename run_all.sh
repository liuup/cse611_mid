#!/usr/bin/env bash
# Run every experiment in order, one at a time.
#
#   ./run_all.sh            # full pipeline, starting from E0 trace collection
#   ./run_all.sh TUNE       # start from a later stage (earlier stages are skipped)
#
# Stages, in order: E0 E1 E2 E3 TUNE E4 E4S E5 E6 FIG
# Each stage deletes only its own outputs before it runs, so a rerun is clean.
# Progress: logs_run_all.txt (stage start times) and logs_<stage>.txt (per-stage output).
set -euo pipefail
cd /root/shang/cse611_mid
PY=.venv/bin/python
export HF_HOME=/root/shang/cse611_mid/.hf_cache PYTHONUNBUFFERED=1

STAGES=(E0 E1 E2 E3 TUNE E4 E4S E5 E6 FIG)
START=${1:-E0}
[[ " ${STAGES[*]} " == *" $START "* ]] || { echo "unknown stage $START (one of: ${STAGES[*]})"; exit 2; }

stage_E0()   { rm -rf traces/s-agent traces/s-single
               $PY collect_traces.py --scenario both --sessions 48 --max-seq 8192 --max-decode 192 > logs_collect.txt 2>&1; }
stage_E1()   { rm -rf results/e1
               $PY pool_model.py --scenario s-agent  --page-sizes 16,32,64 >  logs_e1.txt 2>&1
               $PY pool_model.py --scenario s-single --page-sizes 16,32,64 >> logs_e1.txt 2>&1; }
stage_E2()   { rm -rf results/e2;   $PY microbench.py > logs_e2.txt 2>&1; }
stage_E3()   { rm -rf results/e3;   $PY verify.py --e2e > logs_e3.txt 2>&1; }
stage_TUNE() { rm -rf results/tune; $PY tune_ours.py > logs_tune.txt 2>&1; }
stage_E4()   { rm -f results/e4/e4_main_s-agent.csv
               $PY run_e4.py --scenario s-agent > logs_e4.txt 2>&1; }
stage_E4S()  { rm -f results/e4/e4_main_s-single.csv
               $PY run_e4.py --scenario s-single --policies "Never,Eager-per-turn,Every-step,Ours,Oracle" > logs_e4_single.txt 2>&1; }
stage_E5()   { rm -rf results/e5;   $PY run_e5.py > logs_e5.txt 2>&1; }
stage_E6()   { rm -rf results/e6;   $PY run_e6.py > logs_e6.txt 2>&1; }
stage_FIG()  { $PY analyze.py     >  logs_analyze.txt 2>&1
               $PY analyze_e4.py  >> logs_analyze.txt 2>&1
               $PY analyze_e5.py  >> logs_analyze.txt 2>&1
               $PY analyze_e6.py  >> logs_analyze.txt 2>&1; }

started=0
for s in "${STAGES[@]}"; do
    [[ $s == "$START" ]] && started=1
    if [[ $started == 0 ]]; then echo "=== skip $s"; continue; fi
    echo "=== $(date '+%F %T') $s"
    "stage_$s" || { echo "=== $(date '+%F %T') $s FAILED (see its log)"; exit 1; }
done
echo "=== $(date '+%F %T') DONE"
