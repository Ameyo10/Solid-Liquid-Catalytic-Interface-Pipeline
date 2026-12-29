#!/usr/bin/env bash
# Start the project's GPAW jobs in the background, NPROC MPI processes each,
# at most PHYSICAL_CORES / NPROC at a time; the rest wait in a queue.
# Everything keeps running if you close the terminal.
#
# Run from WSL, inside the project folder:
#   bash launch.sh bulk                 bulk_eos.py for settings.VALIDATION_METALS
#   bash launch.sh bulk Ni Pd           bulk_eos.py for the metals you name
#   bash launch.sh refs                 references.py: a clean slab for every
#                                       VALIDATION_METALS, an atom for every VALIDATION_ADS
#   bash launch.sh refs Cu Ni O         metals become slab references, adsorbates atom references
#   bash launch.sh ads                  adsorption.py: every VALIDATION_METALS x VALIDATION_ADS
#                                       pair, on every site in ADS_SITES
#   bash launch.sh ads Cu Ni O hcp      any mix of metals, adsorbates and sites; a group left
#                                       out falls back to the validation lists / all sites
#   bash launch.sh scan                 diffusion_scan.py: every VALIDATION_METALS x
#                                       VALIDATION_ADS pair (needs the fcc adsorption result)
#   bash launch.sh scan Cu Ni O         any mix of metals and adsorbates, as for ads
#   bash launch.sh neb                  diffusion_neb.py: every VALIDATION_METALS x VALIDATION_ADS
#                                       pair (needs the finished scan); ONE job at a time (memory)
#   bash launch.sh neb Cu C             any mix of metals and adsorbates, as for scan
#   bash launch.sh vac                  vacancy.py for settings.VALIDATION_METALS (needs bulk)
#   bash launch.sh vac Ni Pd            vacancy.py for the metals you name
#   bash launch.sh hop                  minima_hopping.py (CO) for settings.VALIDATION_METALS (needs bulk)
#   bash launch.sh hop Ni Pd            minima_hopping.py for the metals you name
#   bash launch.sh vib                  vibrations.py (CO) for settings.VALIDATION_METALS, on every site
#                                       that minima hopping found (needs hop)
#   bash launch.sh vib Cu hcp top       any mix of metals and sites, as for ads
#   bash launch.sh bands                bands_dos.py for settings.VALIDATION_METALS (needs bulk)
#   bash launch.sh bands Ni Pd          bands_dos.py for the metals you name
#   bash launch.sh water                water_md.py for settings.VALIDATION_METALS (needs bulk);
#                                       1 process per job, its force formulas are not parallel
#   bash launch.sh water Ni Pd          water_md.py for the metals you name
#   bash launch.sh <task> --dry-run ... only check the jobs (no GPAW, nothing started)
#
# Every job is checked with --dry-run first; if one fails, nothing is started.
# Output:  logs/<job>.out          e.g. logs/bulk_eos_Cu.out, logs/refs_slab_Cu.out,
#                                  logs/ads_Cu_C_fcc.out, logs/scan_Cu_C.out, logs/neb_Cu_C.out,
#                                  logs/vac_Cu.out, logs/hop_Cu.out, logs/vib_Cu_hcp.out,
#                                  logs/bands_Cu.out, logs/water_Cu.out
#          logs/launch_<task>.out  when each job started and finished (exit code)
# GPAW's own logs are logs/gpaw_<label>.txt.

set -eo pipefail

cd "$(dirname "$0")"                     # work in the project folder, wherever this is called from
source "$HOME/gpaw-env/bin/activate"     # the venv that has GPAW

NPROC=4             # MPI processes per job
PHYSICAL_CORES=8    # this PC: 8 cores (16 threads); don't run more processes than cores
MAX_JOBS=$(( PHYSICAL_CORES / NPROC ))

usage() {
    sed -n '6,34p' "$0" | sed 's/^# \{0,1\}//' >&2
}

setting() {   # print a list from settings.py, space separated
    python -c "import settings; print(*settings.$1)"
}

found_sites() {   # print the CO sites saved by minima_hopping.py for metal $1 (nothing if none)
    python - "$1" <<'PY'
import sys
from ase.db import connect
import helpers as h
path = h.result_db_path('minhop', sys.argv[1])
if path.exists():
    rows = connect(path).select(step='minimum', metal=sys.argv[1])
    print(*dict.fromkeys(row.site for row in rows))
PY
}

task="${1:-}"
(( $# > 0 )) && shift
dry_run=false              # --dry-run may come anywhere after the task
names=()
for arg in "$@"; do
    if [[ "$arg" == "--dry-run" ]]; then dry_run=true; else names+=("$arg"); fi
done
set -- "${names[@]}"

# Build the queue: each entry is "<log name>|<script and arguments>"
queue=()
add_job() {   # skip a job that is already queued: two copies would share one db
    local job
    for job in "${queue[@]}"; do
        [[ "$job" == "$1" ]] && return 0
    done
    queue+=("$1")
}
case "$task" in
    bulk)
        if (( $# > 0 )); then metals=("$@"); else read -r -a metals <<< "$(setting VALIDATION_METALS)"; fi
        for metal in "${metals[@]}"; do
            add_job "bulk_eos_${metal}|bulk_eos.py ${metal}"
        done
        ;;
    refs)
        if (( $# > 0 )); then
            names=("$@")
        else
            read -r -a names <<< "$(setting VALIDATION_METALS) $(setting VALIDATION_ADS)"
        fi
        all_metals=" $(setting FCC_METALS) "
        for name in "${names[@]}"; do
            if [[ "$all_metals" == *" $name "* ]]; then
                add_job "refs_slab_${name}|references.py slab ${name}"
            else
                add_job "refs_atom_${name}|references.py atom ${name}"
            fi
        done
        ;;
    ads)
        # Sort the names into metals, sites and adsorbates (anything else is
        # treated as an adsorbate, so a typo fails in the dry run).
        all_metals=" $(setting FCC_METALS) "
        all_sites=" $(setting ADS_SITES) "
        metals=(); adsorbates=(); sites=()
        for name in "$@"; do
            if [[ "$all_metals" == *" $name "* ]]; then metals+=("$name")
            elif [[ "$all_sites" == *" $name "* ]]; then sites+=("$name")
            else adsorbates+=("$name")
            fi
        done
        (( ${#metals[@]} > 0 ))     || read -r -a metals     <<< "$(setting VALIDATION_METALS)"
        (( ${#adsorbates[@]} > 0 )) || read -r -a adsorbates <<< "$(setting VALIDATION_ADS)"
        (( ${#sites[@]} > 0 ))      || read -r -a sites      <<< "$(setting ADS_SITES)"
        for metal in "${metals[@]}"; do
            for ads in "${adsorbates[@]}"; do
                for site in "${sites[@]}"; do
                    add_job "ads_${metal}_${ads}_${site}|adsorption.py ${metal} ${ads} --site ${site}"
                done
            done
        done
        ;;
    scan|neb)
        # Same sorting as ads, without sites: the scan always starts at fcc,
        # and the NEB takes its endpoints from the finished scan.
        all_metals=" $(setting FCC_METALS) "
        metals=(); adsorbates=()
        for name in "$@"; do
            if [[ "$all_metals" == *" $name "* ]]; then metals+=("$name")
            else adsorbates+=("$name")
            fi
        done
        (( ${#metals[@]} > 0 ))     || read -r -a metals     <<< "$(setting VALIDATION_METALS)"
        (( ${#adsorbates[@]} > 0 )) || read -r -a adsorbates <<< "$(setting VALIDATION_ADS)"
        for metal in "${metals[@]}"; do
            for ads in "${adsorbates[@]}"; do
                if [[ "$task" == scan ]]; then
                    add_job "scan_${metal}_${ads}|diffusion_scan.py ${metal} ${ads}"
                else
                    add_job "neb_${metal}_${ads}|diffusion_neb.py ${metal} ${ads}"
                fi
            done
        done
        # Every NEB image holds its own GPAW calculator in memory: two NEBs
        # side by side would not fit in WSL's RAM, so run them one after the other.
        [[ "$task" == neb ]] && MAX_JOBS=1
        ;;
    vac)
        if (( $# > 0 )); then metals=("$@"); else read -r -a metals <<< "$(setting VALIDATION_METALS)"; fi
        for metal in "${metals[@]}"; do
            add_job "vac_${metal}|vacancy.py ${metal}"
        done
        ;;
    hop)
        if (( $# > 0 )); then metals=("$@"); else read -r -a metals <<< "$(setting VALIDATION_METALS)"; fi
        for metal in "${metals[@]}"; do
            add_job "hop_${metal}|minima_hopping.py ${metal}"
        done
        ;;
    vib)
        # Sort the names into sites and metals (anything else is treated as a
        # metal, so a typo fails in the dry run).
        all_sites=" $(setting VIB_SITES) "
        metals=(); sites=()
        for name in "$@"; do
            if [[ "$all_sites" == *" $name "* ]]; then sites+=("$name")
            else metals+=("$name")
            fi
        done
        (( ${#metals[@]} > 0 )) || read -r -a metals <<< "$(setting VALIDATION_METALS)"
        for metal in "${metals[@]}"; do
            metal_sites=("${sites[@]}")
            # No site named: use the ones minima hopping found. If there are none,
            # queue 'top' so the dry run stops with the reason.
            (( ${#metal_sites[@]} > 0 )) || read -r -a metal_sites <<< "$(found_sites "$metal")"
            (( ${#metal_sites[@]} > 0 )) || metal_sites=(top)
            for site in "${metal_sites[@]}"; do
                add_job "vib_${metal}_${site}|vibrations.py ${metal} --site ${site}"
            done
        done
        ;;
    bands)
        if (( $# > 0 )); then metals=("$@"); else read -r -a metals <<< "$(setting VALIDATION_METALS)"; fi
        for metal in "${metals[@]}"; do
            add_job "bands_${metal}|bands_dos.py ${metal}"
        done
        ;;
    water)
        if (( $# > 0 )); then metals=("$@"); else read -r -a metals <<< "$(setting VALIDATION_METALS)"; fi
        for metal in "${metals[@]}"; do
            add_job "water_${metal}|water_md.py ${metal}"
        done
        # Classical force field: more processes would only repeat the same work.
        NPROC=1
        ;;
    *)
        usage
        exit 1
        ;;
esac

# Check every job first: wrong names, missing bulk results etc. show up here,
# not hours later in a log file.
for job in "${queue[@]}"; do
    read -r -a cmd <<< "${job#*|}"
    if ! python "${cmd[@]}" --dry-run; then
        echo "Dry run failed for: ${cmd[*]}  -- nothing started." >&2
        exit 1
    fi
done
if $dry_run; then
    exit 0
fi

# One thread per MPI process; otherwise the maths libraries start extra threads
# and the jobs fight over the cores.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p logs
queue_log="logs/launch_${task}.out"

# The queue runs in a background subshell that ignores the terminal's hang-up
# signal (like nohup); the jobs it starts inherit that.
(
    trap '' HUP
    declare -A label_of=()      # PID -> log name of each running job

    finish_one() {              # wait for any one job to end, report it
        local pid='' status=0
        wait -n -p pid || status=$?
        echo "$(date '+%F %T')  finished ${label_of[$pid]}  (exit $status)"
        unset "label_of[$pid]"
    }

    for job in "${queue[@]}"; do
        while (( ${#label_of[@]} >= MAX_JOBS )); do
            finish_one
        done
        label="${job%%|*}"
        read -r -a cmd <<< "${job#*|}"
        mpiexec -n "$NPROC" gpaw python -- "${cmd[@]}" > "logs/${label}.out" 2>&1 &
        label_of[$!]="$label"
        echo "$(date '+%F %T')  started  ${label}  (PID $!)  ->  logs/${label}.out"
    done
    while (( ${#label_of[@]} > 0 )); do
        finish_one
    done
    echo "$(date '+%F %T')  all done"
) > "$queue_log" 2>&1 &

echo "Queued ${#queue[@]} job(s), at most $MAX_JOBS at a time:"
for job in "${queue[@]}"; do
    echo "  ${job#*|}   ->  logs/${job%%|*}.out"
done
echo "Progress:  tail -f $queue_log"
