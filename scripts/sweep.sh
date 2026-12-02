#!/usr/bin/env bash
set -euo pipefail

PLAN=${PLAN:-scaling}
REPS=${REPS:-5}
STEPS=${STEPS:-100}
ON_GPU=0
case $PLAN in gpu|ncu) ON_GPU=1 ;; esac
if [ "$ON_GPU" = 1 ]; then VERSIONS=${VERSIONS:-gpu}; else VERSIONS=${VERSIONS:-"serial omp hybrid"}; fi
SRUN=${SRUN:-srun}
SNAP_STORE=${SNAP_STORE:-$HOME/twostream-snap}
A=0.5
START=25
NODE_CORES=${NODE_CORES:-64}
LADDER=${LADDER:-1:2:4:8:16:32:64}
HYBRID_RANKS=${HYBRID_RANKS:-1:2:4:8}
NCU_METRICS=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed
# the CPU sweep stops at 6400, the GPU keeps the large sizes where it pulls ahead
case $PLAN in
  split)   SIZES=${SIZES:-6400:51200} ;;
  gpu|ncu) SIZES=${SIZES:-100:400:1600:6400:25600:51200} ;;
  *)       SIZES=${SIZES:-100:1600:6400} ;;
esac
# checkpoints are made with every core the job holds, which is 16 on the GPU jobs
SAVE_CORES=${SAVE_CORES:-${SLURM_CPUS_ON_NODE:-$NODE_CORES}}

export OMP_PROC_BIND=close
export OMP_PLACES=cores

configs() {
  case $PLAN in
    # ts_gpu picks each kernel's block count itself (gpu.cu), so there is one configuration per size
    gpu) echo "gpu 1 1" ;;
    split) printf 'hybrid %s\n' "64 1" "16 4" "8 8" "2 32" "1 64" ;;
    *)
      echo "serial 1 1"
      for t in ${LADDER//:/ }; do echo "omp 1 $t"; done
      for r in ${HYBRID_RANKS//:/ }; do echo "hybrid $r 8"; done
      ;;
  esac
}

# job steps must not read the loop's stdin, so --input=none. block:block packs each rank's cores in one socket where it can.
# the first argument is the core count, a step only spans a second node when it needs more cores than one node has.
step() {
  local nodes=$(( ($1 + NODE_CORES - 1) / NODE_CORES ))
  shift
  "$SRUN" --input=none -N"$nodes" --distribution=block:block "$@"
}

require_node_cores() {
  local held=${SLURM_JOB_CPUS_PER_NODE%%(*}
  if [ "$held" != "$NODE_CORES" ]; then
    echo "the job must hold $NODE_CORES cores per node, use --ntasks-per-node $NODE_CORES" >&2
    exit 1
  fi
}
if [ -z "${SMOKE:-}" ] && [ "$SRUN" = srun ] && [ "$ON_GPU" = 0 ]; then require_node_cores; fi

if [ -e snap ] && [ ! -L snap ]; then echo "snap exists and is not a link, move it first" >&2; exit 1; fi
mkdir -p "$SNAP_STORE"
ln -sfn "$SNAP_STORE" snap

echo "host $(hostname), $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null || true)"
echo "plan $PLAN, sizes $SIZES, $REPS repeats, $STEPS steps, versions $VERSIONS"
if [ "$SRUN" = srun ] && [ "$ON_GPU" = 0 ]; then
  step 64 -n1 -c64 --cpu-bind=cores,verbose true
  step 32 -n4 -c8 --cpu-bind=cores,verbose true
fi

for pc in ${SIZES//:/ }; do
  file="snap/state_A${A}_pc${pc}_t${START}.bin"
  if [ ! -f "$file" ]; then
    # save refuses to replace a checkpoint, so clear a leftover t0 file from an interrupted save
    rm -f "snap/state_A${A}_pc${pc}_t0.bin"
    OMP_NUM_THREADS=$SAVE_CORES step "$SAVE_CORES" -n1 -c"$SAVE_CORES" ./build/ts_omp save "$A" "$pc"
  fi
done

mkdir -p output
if [ "$PLAN" = ncu ]; then
  # the first two launches are the start-up check, then 3 kernels per step for 5 steps
  for pc in ${SIZES//:/ }; do
    TS_TIMING_FILE=/dev/null step 1 -n1 -c1 --gpus=1 ncu --csv --page raw --log-file "output/ncu_pc$pc.csv" --metrics "$NCU_METRICS" \
      --launch-skip 2 --launch-count 15 ./build/ts_gpu time "$A" "$pc" "$START" 5
  done
  exit 0
fi

for pc in ${SIZES//:/ }; do
  configs | while read -r bin ranks threads; do
    case " $VERSIONS " in *" $bin "*) ;; *) continue ;; esac
    cpus=$threads
    gpu_flag=()
    if [ "$bin" = gpu ]; then cpus=1; gpu_flag=(--gpus=1); fi
    for rep in $(seq "$REPS"); do
      echo "== $bin ranks $ranks threads $threads perCell $pc repeat $rep"
      OMP_NUM_THREADS=$cpus step $((ranks * cpus)) -n"$ranks" -c"$cpus" --cpu-bind=cores ${gpu_flag[@]+"${gpu_flag[@]}"} "./build/ts_$bin" time "$A" "$pc" "$START" "$STEPS"
    done
  done
done

awk -F, -v tol=1e-9 '
  NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i; next }
  {
    k = $col["perCell"]
    off = 0
    n = split("ke fe momentum", names, " ")
    for (j = 1; j <= n; j++) {
      v = $col[names[j]]
      if (!((k, j) in ref)) ref[k, j] = v
      d = v - ref[k, j]
      if (d < 0) d = -d
      s = ref[k, j] < 0 ? -ref[k, j] : ref[k, j]
      if (d > tol * (s > 1 ? s : 1)) off = 1
    }
    if (off) { bad++; print "MISMATCH", $0 }
  }
  END {
    if (bad) { print bad, "rows disagree with the first row of their size"; exit 1 }
    print "all rows agree with the first row of their size"
  }' output/timing.csv
