#!/usr/bin/env bash
# Submit geometry-dependent BO runs to PBS (DRY_RUN=1 to preview).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PBS="${SCRIPT_DIR}/run_bo100_geometry.pbs"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/results/bayesian_optimization}"
INITIAL_DESIGN_ROOT="${INITIAL_DESIGN_ROOT:-${PROJECT_ROOT}/data/initial_designs}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LOGDIR="${LOGDIR:-${OUTPUT_ROOT}/logs}"
DRY_RUN="${DRY_RUN:-0}"

REPS=(3d_smiles 3d_dft 4d_smiles 4d_dft)
SIZES=(20 100 300 500 800 1000)
DESIGNS=(0 1 2 3 4 5 6 7 8 9)

if [[ "${DRY_RUN}" != "1" ]] && ! command -v qsub >/dev/null 2>&1; then
    echo "ERROR: qsub was not found. This script needs PBS; use DRY_RUN=1 to preview." >&2
    exit 1
fi

mkdir -p "${LOGDIR}"
submitted=0
complete=0
existing=0

for N in "${SIZES[@]}"; do
    # Larger initial sets need longer walltime.
    if (( N <= 100 )); then
        WALL="03:00:00"
    elif (( N <= 500 )); then
        WALL="04:00:00"
    elif (( N <= 800 )); then
        WALL="05:00:00"
    else
        WALL="08:00:00"
    fi
    MEM="48gb"

    for REP in "${REPS[@]}"; do
        for DESIGN in "${DESIGNS[@]}"; do
            N_PAD=$(printf "%04d" "${N}")
            D_PAD=$(printf "%03d" "${DESIGN}")
            RUN_DIR="${OUTPUT_ROOT}/by_target/homolumogap/ei/minimize/${REP}/matern52/ninit_${N_PAD}/design_${D_PAD}"
            STATUS="${RUN_DIR}/status.json"

            if [[ -f "${STATUS}" ]]; then
                if grep -Eq '"status"[[:space:]]*:[[:space:]]*"complete"' "${STATUS}"; then
                    echo "SKIP complete: ${REP} N=${N} design=${D_PAD}"
                    ((complete+=1))
                else
                    echo "SKIP existing run (not resumable; review before restart): ${REP} N=${N} design=${D_PAD}"
                    ((existing+=1))
                fi
                continue
            fi

            JOBNAME="b100_${REP}_${N}_${DESIGN}"
            if [[ "${DRY_RUN}" == "1" ]]; then
                echo "DRY RUN: ${JOBNAME} wall=${WALL} mem=${MEM}"
            else
                echo "SUBMIT: ${JOBNAME} wall=${WALL} mem=${MEM}"
                qsub \
                    -N "${JOBNAME}" \
                    -o "${LOGDIR}/${JOBNAME}.log" \
                    -l "select=1:ncpus=2:mem=${MEM}" \
                    -l "walltime=${WALL}" \
                    -v "REP=${REP},NINIT=${N},DESIGN=${DESIGN},PROJECT_ROOT=${PROJECT_ROOT},PYTHON_BIN=${PYTHON_BIN},INITIAL_DESIGN_ROOT=${INITIAL_DESIGN_ROOT},OUTPUT_ROOT=${OUTPUT_ROOT}" \
                    "${PBS}"
            fi
            ((submitted+=1))
        done
    done
done

echo "Complete: ${complete} | Existing: ${existing} | New: ${submitted} | Total: 240"
