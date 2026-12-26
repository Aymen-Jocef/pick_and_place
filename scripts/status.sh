#!/bin/bash
# State of the detached jobs and the last training numbers.
cd "$(dirname "$0")/.."
for f in runs/jobs/*.pid; do
  n=$(basename "$f" .pid); p=$(cat "$f")
  if ! flock -n "runs/jobs/$n.lock" true; then s="RUNNING (pid $p, $(ps -o etime= -p "$p" | tr -d ' '))"
  elif [ -f "runs/jobs/$n.exit" ]; then s="ended with exit code $(cat "runs/jobs/$n.exit") (0 = finished)"
  else s="INTERRUPTED (killed or reboot)"; fi
  echo "$n: $s"; grep -a "step:\|PIPELINE\|Error" "runs/jobs/$n.log" | tail -2 | sed 's/^/   /'
done
python3 - <<'P'
import glob, json, os, time
f = max(glob.glob("runs/ppo_*/metrics.jsonl"), key=os.path.getmtime, default="")      # the run updated last
if os.path.exists(f):
    r = [json.loads(x) for x in open(f) if x.endswith("}\n")]
    if r:
        a = r[-1]
        print(f"{f.split('/')[1]}: {a['steps']/1e6:.2f} M steps, {a['hours']:.2f} h of training, {a['sps']} steps/s, last update {time.time()-os.path.getmtime(f):.0f} s ago")
        print(f"     randomisation level {a['level']}, training success {a['train_success']:.0%}, share of episodes reaching each stage: {a['stages']}")
        v = [(round(x['steps']/1e6, 1), x['val_success']) for x in r if 'val_success' in x]
        print("     validation at full randomisation (M steps, success):", v[-6:])
P
