#!/usr/bin/env bash
# Consolidate any stray data directory into anurag/voicerag_data.
#
# PORTABLE: derives every path from this script's own location, so it works on
# jupyter-pod (NFS at /workspace) and kls-headnode (same NFS at ~) alike.
#
# Touches ONLY directories created by this project:
#   <base>/voicerag_data          (stray, from the earlier notebook default)
#   <anurag>/voicerag_data        (destination)
#
#   bash scripts/relocate.sh            # show the plan, change nothing
#   bash scripts/relocate.sh --apply    # execute
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ANURAG="$(dirname "$REPO")"
BASE="$(dirname "$(dirname "$ANURAG")")"
NEW="$ANURAG/voicerag_data"

# Every place the old default could have landed, on either host.
CANDIDATES=("$BASE/voicerag_data" "$HOME/voicerag_data" "/workspace/voicerag_data")

APPLY=0
[ "${1:-}" = "--apply" ] && APPLY=1

echo "════════ CONTEXT ════════"
echo "  host        : $(hostname -s 2>/dev/null || hostname)"
echo "  repo        : $REPO"
echo "  destination : $NEW"
df -h "$ANURAG" 2>/dev/null | awk 'NR==2{printf "  free        : %s of %s\n",$4,$2}'

echo
echo "════════ STRAY DIRECTORIES ════════"
FOUND=()
seen=""
for c in "${CANDIDATES[@]}"; do
  real="$(readlink -f "$c" 2>/dev/null || echo "$c")"
  case " $seen " in *" $real "*) continue ;; esac
  seen="$seen $real"
  [ "$real" = "$(readlink -f "$NEW" 2>/dev/null || echo "$NEW")" ] && continue
  if [ -d "$real" ]; then
    sz="$(du -sh "$real" 2>/dev/null | cut -f1)"
    n="$(find "$real" -mindepth 1 -maxdepth 1 2>/dev/null | wc -l)"
    echo "  FOUND  $real   ($sz, $n entries)"
    [ "$n" -gt 0 ] && FOUND+=("$real")
  else
    echo "  absent $real"
  fi
done

echo
echo "════════ RUNNING DOWNLOADS (this host only) ════════"
pgrep -af '01_download.py' 2>/dev/null | sed 's/^/  /' || echo "  none on $(hostname -s)"
echo "  !! A download started on jupyter-pod is INVISIBLE here. Check there too."

if [ ${#FOUND[@]} -eq 0 ]; then
  echo
  echo "════════ NOTHING TO MOVE ════════"
  mkdir -p "$NEW" 2>/dev/null
  cat <<EOF
  No stray data found. Data root is already correct:

    export VOICERAG_ROOT="$NEW"

  Start the download:
    cd "$REPO"
    mkdir -p logs
    nohup python3 scripts/01_download.py --root "$NEW" --models > logs/download.log 2>&1 &
    tail -f logs/download.log
EOF
  exit 0
fi

if [ "$APPLY" -eq 0 ]; then
  echo
  echo "════════ PLAN (nothing done yet) ════════"
  echo "  1. stop any 01_download.py on THIS host"
  echo "  2. mkdir -p $NEW"
  for f in "${FOUND[@]}"; do echo "  3. move contents of $f -> $NEW"; done
  echo "  4. rmdir the emptied source(s)"
  echo
  echo "  Re-run with --apply to execute."
  exit 0
fi

echo
echo "════════ APPLYING ════════"
if pgrep -f '01_download.py' >/dev/null 2>&1; then
  pkill -f '01_download.py' && echo "  stopped local download"; sleep 3
else
  echo "  no local download running"
fi

mkdir -p "$NEW" && echo "  destination ready"

for src in "${FOUND[@]}"; do
  echo "  -- moving from $src --"
  shopt -s dotglob nullglob
  for item in "$src"/*; do
    base="$(basename "$item")"
    if [ -e "$NEW/$base" ]; then
      echo "     SKIP  $base (exists at destination)"
    else
      mv "$item" "$NEW/" && echo "     moved $base"
    fi
  done
  shopt -u dotglob nullglob
  rmdir "$src" 2>/dev/null && echo "     removed empty $src" \
    || echo "     $src not empty, left in place"
done

echo
echo "════════ DONE ════════"
cat <<EOF
  export VOICERAG_ROOT="$NEW"

  cd "$REPO"
  mkdir -p logs
  nohup python3 scripts/01_download.py --root "$NEW" --models > logs/download.log 2>&1 &
  tail -f logs/download.log
EOF
