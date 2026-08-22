#!/usr/bin/env bash
# Preflight survey for an unknown SLURM cluster.
# Safe to run on the login node: reads state, allocates nothing heavy.
# Usage:  bash scripts/00_preflight.sh 2>&1 | tee preflight.log

set -uo pipefail   # deliberately NOT -e: we want every probe to run even if one fails

hr()  { printf '\n%s\n' "════════════════════════════════════════════════════════════"; }
sec() { hr; printf '  %s\n' "$1"; hr; }
have(){ command -v "$1" >/dev/null 2>&1; }

sec "0. HOST"
echo "host      : $(hostname -f 2>/dev/null || hostname)"
echo "user      : $USER"
echo "date      : $(date -Is)"
echo "os        : $(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME" || uname -sr)"
echo "kernel    : $(uname -r)"
echo "cpus      : $(nproc) logical"
echo "mem       : $(free -g 2>/dev/null | awk '/^Mem:/{print $2" GB"}')"

sec "1. SLURM — partitions, GPU types, limits"
if have sinfo; then
  echo "-- partitions --"
  sinfo -o "%20P %8a %12l %8D %10T %N" 2>/dev/null | head -30
  echo
  echo "-- GPU-capable nodes (GRES) --"
  sinfo -o "%20P %8D %40G" 2>/dev/null | grep -i -E 'gpu|h200|h100|a100' | head -20
  echo
  echo "-- your accounts / QOS --"
  sacctmgr -nP show assoc user="$USER" format=Account,Partition,QOS,MaxWall 2>/dev/null | head -20 \
    || echo "(sacctmgr unavailable)"
  echo
  echo "-- your queued/running jobs --"
  squeue -u "$USER" 2>/dev/null | head -10
  echo
  echo "!! Record the exact partition name and GRES string; they go in every sbatch script."
else
  echo "sinfo not found — is this a login node? (module load slurm ?)"
fi

sec "2. STORAGE — quotas and candidate roots"
echo "-- candidate scratch roots --"
for v in SCRATCH WORK PROJECT DATA TMPDIR LOCAL_SCRATCH; do
  val="${!v:-}"
  [ -n "$val" ] && printf '  $%-14s = %s\n' "$v" "$val"
done
for p in "/scratch/$USER" "/work/$USER" "/lustre/$USER" "/gpfs/$USER" "/data/$USER" "$HOME/scratch"; do
  [ -d "$p" ] && printf '  %-30s exists\n' "$p"
done
echo
echo "-- filesystem free space --"
df -h "$HOME" ${SCRATCH:+"$SCRATCH"} ${WORK:+"$WORK"} /tmp 2>/dev/null | sort -u
echo
echo "-- quota --"
if have lfs && df -T "$HOME" 2>/dev/null | grep -q lustre; then
  lfs quota -h -u "$USER" "$HOME" 2>/dev/null
fi
quota -s 2>/dev/null | head -20 || echo "(quota command unavailable — check your cluster docs)"
echo
echo "!! NEED ≥300 GB (500 GB comfortable): dataset 56 + processed 80 + index 135 + ckpt 30."

sec "3. INTERNET REACHABILITY (the critical one)"
probe_net() {
  local where="$1"
  if have curl; then
    curl -sS -m 12 -o /dev/null -w "  huggingface.co  -> HTTP %{http_code} in %{time_total}s\n" \
      https://huggingface.co/api/models 2>&1 || echo "  huggingface.co  -> UNREACHABLE"
    curl -sS -m 12 -o /dev/null -w "  pypi.org        -> HTTP %{http_code} in %{time_total}s\n" \
      https://pypi.org/simple/ 2>&1 || echo "  pypi.org        -> UNREACHABLE"
  else
    echo "  curl not available"
  fi
  echo "  proxy vars: HTTP_PROXY=${HTTP_PROXY:-unset} HTTPS_PROXY=${HTTPS_PROXY:-unset}"
}
echo "-- from THIS node ($(hostname -s)) --"
probe_net login

echo
echo "-- from a COMPUTE node (2-min test allocation) --"
if have srun; then
  timeout 180 srun --time=00:02:00 --ntasks=1 --cpus-per-task=1 --mem=2G \
    bash -c 'echo "  node: $(hostname -s)"; curl -sS -m 12 -o /dev/null -w "  huggingface.co  -> HTTP %{http_code}\n" https://huggingface.co/api/models 2>&1 || echo "  huggingface.co  -> UNREACHABLE"' \
    2>&1 | sed 's/^/  /' \
    || echo "  (could not get a test allocation — try again, or add --partition=<name>)"
else
  echo "  srun unavailable"
fi
echo
echo "!! If compute nodes are UNREACHABLE: all downloads run on the login node (Step 2 of RUNBOOK),"
echo "!! and you must set HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1 inside sbatch jobs."

sec "4. MODULES"
if have module; then
  echo "-- CUDA --";    module avail 2>&1 | tr ' ' '\n' | grep -i '^cuda'    | sort -u | head -15
  echo "-- Python --";  module avail 2>&1 | tr ' ' '\n' | grep -iE '^(python|anaconda|miniconda)' | sort -u | head -15
  echo "-- compilers/MPI --"; module avail 2>&1 | tr ' ' '\n' | grep -iE '^(gcc|nvhpc|openmpi)' | sort -u | head -10
  echo; echo "currently loaded:"; module list 2>&1 | head -20
else
  echo "no 'module' command (Lmod/Tcl modules absent) — may be a container-based cluster"
fi

sec "5. TOOLCHAIN"
for t in uv conda mamba micromamba python3 git git-lfs apptainer singularity docker nvcc rsync tmux screen aria2c; do
  if have "$t"; then printf '  %-12s %s\n' "$t" "$(command -v "$t")"; else printf '  %-12s -\n' "$t"; fi
done
echo
python3 --version 2>&1 | sed 's/^/  /'
have nvcc && nvcc --version 2>&1 | tail -2 | sed 's/^/  /'

sec "6. GPU VISIBILITY FROM THIS NODE"
if have nvidia-smi; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv 2>&1 | sed 's/^/  /'
else
  echo "  no nvidia-smi here (normal on a login node — GPUs live on compute nodes)"
fi

sec "SUMMARY — what to send back"
cat <<'EOF'
  1. Exact partition name + GRES string       (section 1)
  2. Scratch path and free space / quota      (section 2)
  3. Whether COMPUTE nodes reach the internet (section 3)  <-- most important
  4. CUDA + Python module names               (section 4)
  5. Whether uv / conda / apptainer exist     (section 5)

  Then:  export VOICERAG_ROOT=<scratch>/voicerag
         bash env/setup.sh
EOF
echo
