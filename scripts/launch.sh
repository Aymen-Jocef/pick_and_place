#!/bin/bash
# Run a long job detached from the terminal: launch.sh NAME COMMAND...
# Files: runs/jobs/NAME.log (appended), NAME.pid, NAME.exit (exit code, only once it has ended), NAME.cmd
set -eu
cd "$(dirname "$0")/.."
name=$1; shift
d=$PWD/runs/jobs; mkdir -p "$d"
exec 9>"$d/$name.lock"
flock -n 9 || { echo "$name is already running (pid $(cat "$d/$name.pid"))"; exit 1; }
rm -f "$d/$name.exit"
printf '%q ' "$@" > "$d/$name.cmd"
# the job keeps the lock (descriptor 9) while it lives
setsid nohup nice -n 10 bash -c 'd=$1; shift; echo $$ > "$d.pid"; echo "$(date "+%F %T") start: $*"; "$@"; c=$?; echo "$(date "+%F %T") exit code $c"; echo $c > "$d.exit"' \
  _ "$d/$name" "$@" >> "$d/$name.log" 2>&1 < /dev/null &
sleep 0.5
echo "$name started: pid $(cat "$d/$name.pid"), log $d/$name.log"
