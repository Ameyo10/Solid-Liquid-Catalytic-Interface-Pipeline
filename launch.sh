#!/usr/bin/env bash
# Start bulk_eos.py for several metals side by side, 4 MPI processes each,
# in the background (they keep running if you close the terminal).
#
# Run from WSL, inside the project folder:
#   bash launch.sh --dry-run          check the validation metals, no GPAW
#   bash launch.sh                    run the validation metals (settings.VALIDATION_METALS)
#   bash launch.sh Ni Pd              run the metals you name
#
# Output of each job goes to logs/bulk_eos_<metal>.out
# (GPAW's own logs are logs/gpaw_<metal>_relax.txt, logs/gpaw_<metal>_eos_<i>.txt).

set -eo pipefail

cd "$(dirname "$0")"                     # work in the project folder, wherever this is called from
source "$HOME/gpaw-env/bin/activate"     # the venv that has GPAW

NPROC=4             # MPI processes per job
PHYSICAL_CORES=8    # this PC: 8 cores (16 threads); don't start more processes than cores

dry_run=false
if [[ "${1:-}" == "--dry-run" ]]; then
    dry_run=true
    shift
fi

# Metals: the ones given on the command line, else VALIDATION_METALS from settings.py
if (( $# > 0 )); then
    metals=("$@")
else
    read -r -a metals <<< "$(python -c 'import settings; print(*settings.VALIDATION_METALS)')"
fi

if $dry_run; then
    for metal in "${metals[@]}"; do
        python bulk_eos.py "$metal" --dry-run
    done
    exit 0
fi

if (( ${#metals[@]} * NPROC > PHYSICAL_CORES )); then
    echo "Refusing: ${#metals[@]} jobs x $NPROC processes > $PHYSICAL_CORES cores." >&2
    echo "Start at most $(( PHYSICAL_CORES / NPROC )) metals at a time." >&2
    exit 1
fi

# One thread per MPI process; otherwise the maths libraries start extra threads
# and the jobs fight over the cores.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p logs
for metal in "${metals[@]}"; do
    out="logs/bulk_eos_${metal}.out"
    nohup mpiexec -n "$NPROC" gpaw python -- bulk_eos.py "$metal" > "$out" 2>&1 &
    echo "started $metal  (PID $!)  ->  $out"
done
echo "Follow one with:  tail -f logs/bulk_eos_<metal>.out"
