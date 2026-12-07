#!/usr/bin/env bash
# usage: submit.sh <config-name> <ns|burgers> <HH:MM:SS> [gpu-type]
# One run directory per job, locally runs/<config>/ and on the cluster $NS/<config>/.
set -euo pipefail
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=gc.auto GIT_CONFIG_VALUE_0=0
ROOT=$(git rev-parse --show-toplevel); cd "$ROOT"
LANE=experiments/unified-head-span
RUN=${1:?config}; PROB=${2:?problem}; TL=${3:?time}; GPU=${4:-a100}
NS=/cluster/tufts/paralab/tawal01/hard-hoat-20261206
REMOTE="$NS/$RUN"; LOCAL="$ROOT/$LANE/runs/$RUN"
[[ -f "$LANE/configs/$RUN.json" ]] || { echo "no config $RUN" >&2; exit 2; }
[[ ! -e "$LOCAL" ]] || { echo 'run directory already exists' >&2; exit 2; }
if [[ -n "${AFTER_OK:-}" ]]; then
  [[ "$AFTER_OK" =~ ^[0-9]+$ ]] || { echo 'AFTER_OK must be one numeric job id' >&2; exit 2; }
  rg -l -x --fixed-strings "$AFTER_OK" "$LANE"/runs/hoat-*/JOB_ID.txt >/dev/null || { echo 'dependency lacks an owned lane receipt' >&2; exit 2; }
fi
git diff --quiet HEAD -- "$LANE" || { echo 'commit all experiment files first' >&2; exit 2; }
[[ -z "$(git ls-files --others --exclude-standard "$LANE" | grep -v '^experiments/unified-head-span/runs/')" ]] || { echo 'untracked experiment files' >&2; exit 2; }
if [[ "$RUN" == hoat-* ]]; then
  IFS=: read -r HRS MINS SECS <<< "$TL"
  RESERVE=$((10#$HRS * 3600 + 10#$MINS * 60 + 10#$SECS))
  /home/tahmid/Dev/.venv/bin/python "$LANE/cluster/hoat_accounting.py" --no-write --reserve-seconds "$RESERVE"
fi
DRIVER=unified_ns.py; [[ "$PROB" == burgers ]] && DRIVER=unified_burgers.py; DRIVER=${5:-$DRIVER}; MEM=${MEM:-64G}
GRES="gpu:$GPU:1"; [[ "$GPU" == any || "$GPU" == any80 ]] && GRES="gpu:1"
[[ "$GPU" == a10080 ]] && GRES="gpu:a100:1"
[[ "$GPU" == a10040 ]] && GRES="gpu:a100:1"
mkdir -p "$LOCAL"
git rev-parse HEAD > "$LOCAL/COMMIT.txt"
git archive --format=tar.gz --output="$LOCAL/code.tar.gz" HEAD "$LANE/PROTOCOL.md" "$LANE/HOAT-PROTOCOL.md" "$LANE/configs" "$LANE/$PROB"
sed -e "s|@RUN@|$RUN|g" -e "s|@TIME@|$TL|" -e "s|@PROB@|$PROB|" -e "s|@DRIVER@|$DRIVER|" \
    -e "s/gpu:a100:1/$GRES/" -e "s/--mem=64G/--mem=$MEM/" "$LANE/cluster/job.sbatch" > "$LOCAL/job.sbatch"
if [[ -n "${AFTER_OK:-}" ]]; then
  sed -i "/#SBATCH --gres=/a #SBATCH --dependency=afterok:$AFTER_OK" "$LOCAL/job.sbatch"
fi
if [[ "$GPU" == any ]]; then
  sed -i '/#SBATCH --gres=/a #SBATCH --constraint=a100|h100|h200' "$LOCAL/job.sbatch"
elif [[ "$GPU" == any80 ]]; then
  sed -i '/#SBATCH --gres=/a #SBATCH --constraint=a100-80G|h100|h200' "$LOCAL/job.sbatch"
elif [[ "$GPU" == a10080 ]]; then
  sed -i '/#SBATCH --gres=/a #SBATCH --constraint=a100-80G' "$LOCAL/job.sbatch"
elif [[ "$GPU" == a10040 ]]; then
  sed -i '/#SBATCH --gres=/a #SBATCH --constraint=a100-40G' "$LOCAL/job.sbatch"
fi
cd "$LOCAL"; sha256sum COMMIT.txt code.tar.gz job.sbatch > INPUTS.sha256
BEFORE=$(ssh tufts-login "squeue -u tawal01 -h -o '%j'" | grep -c "^uhs_$RUN\$" || true)
[[ "$BEFORE" -eq 0 ]] || { echo "job uhs_$RUN already queued" >&2; exit 3; }
ssh tufts-login "mkdir -p '$NS'; mkdir '$REMOTE'"
scp -q COMMIT.txt code.tar.gz job.sbatch INPUTS.sha256 "tufts-login:$REMOTE/"
ssh tufts-login "cd '$REMOTE' && sha256sum -c --quiet INPUTS.sha256 && mkdir code && tar -xzf code.tar.gz -C code"
JOB_ID=$(ssh tufts-login "cd '$REMOTE' && sbatch --parsable job.sbatch")
[[ "$JOB_ID" =~ ^[0-9]+$ ]] || { echo "unexpected scheduler reply $JOB_ID" >&2; exit 4; }
echo "$JOB_ID" > JOB_ID.txt; echo "$REMOTE" > REMOTE.txt
AFTER=$(ssh tufts-login "squeue -u tawal01 -h -o '%j'" | grep -c "^uhs_$RUN\$" || true)
[[ "$AFTER" -le 1 ]] || echo "WARNING: $AFTER jobs named uhs_$RUN" >&2
echo "submitted $RUN job $JOB_ID"
