#!/usr/bin/env bash
# Run all sample candidates and generate latency report

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STARTER_KIT_DIR="${STARTER_KIT_DIR:-$(dirname "$PROJECT_DIR")/iicpc}"

if [[ ! -d "$STARTER_KIT_DIR/harness" ]]; then
    echo "ERROR: STARTER_KIT_DIR not set correctly. Current: $STARTER_KIT_DIR"
    exit 1
fi

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUT_DIR="$PROJECT_DIR/runs/benchmark_$TIMESTAMP"
mkdir -p "$OUT_DIR"

echo "Running all samples..."
echo "Project: $PROJECT_DIR"
echo "Kit: $STARTER_KIT_DIR"
echo "Output: $OUT_DIR"

# List all candidates
CANDIDATES=$(python3 -m harness candidates 2>/dev/null | grep -E '^candidate_' | head -6)

for cand in $CANDIDATES; do
    echo "=== Running $cand ==="
    
    # Copilot mode
    python3 -m harness run \
        --class "$PROJECT_DIR/adapters/notebook.py:InterviewerSystem" \
        --candidate "$STARTER_KIT_DIR/candidates/$cand" \
        --mode copilot \
        --script "$STARTER_KIT_DIR/examples/scripts/demo_script.json" \
        --out "$OUT_DIR/${cand}_copilot" < /dev/null \
        2>&1 | tee "$OUT_DIR/${cand}_copilot.log"
    
    # AI-only mode
    python3 -m harness run \
        --class "$PROJECT_DIR/adapters/notebook.py:InterviewerSystem" \
        --candidate "$STARTER_KIT_DIR/candidates/$cand" \
        --mode ai_only \
        --script "$STARTER_KIT_DIR/examples/scripts/demo_script.json" \
        --out "$OUT_DIR/${cand}_ai_only" < /dev/null \
        2>&1 | tee "$OUT_DIR/${cand}_ai_only.log"
done

# Reproducibility check
python3 -m harness repro \
    --class "$PROJECT_DIR/adapters/notebook.py:InterviewerSystem" \
    --candidate "$STARTER_KIT_DIR/candidates/candidate_02" \
    --mode copilot \
    --script "$STARTER_KIT_DIR/examples/scripts/demo_script.json" \
    --out "$OUT_DIR/candidate_02_repro" < /dev/null \
    2>&1 | tee "$OUT_DIR/candidate_02_repro.log"

# Stdio subprocess check
python3 -m harness run \
    --cmd "python3 -u $PROJECT_DIR/adapters/stdio_main.py" \
    --candidate "$STARTER_KIT_DIR/candidates/candidate_04" \
    --mode ai_only \
    --script "$STARTER_KIT_DIR/examples/scripts/demo_script.json" \
    --out "$OUT_DIR/candidate_04_stdio" < /dev/null \
    2>&1 | tee "$OUT_DIR/candidate_04_stdio.log"

# Ranking check across all candidates (shared job description required by harness rank)
for cand in $CANDIDATES; do
    python3 -m harness run \
        --class "$PROJECT_DIR/adapters/notebook.py:InterviewerSystem" \
        --candidate "$STARTER_KIT_DIR/candidates/$cand" \
        --job-description "$STARTER_KIT_DIR/ranking/job_description.md" \
        --mode copilot \
        --script "$STARTER_KIT_DIR/examples/scripts/demo_script.json" \
        --out "$OUT_DIR/${cand}_rank_input" < /dev/null \
        > "$OUT_DIR/${cand}_rank_input.log" 2>&1
done

python3 -m harness rank \
    --class "$PROJECT_DIR/adapters/notebook.py:InterviewerSystem" \
    --runs "$OUT_DIR"/candidate_*_rank_input \
    --out "$OUT_DIR/rank_all" < /dev/null \
    2>&1 | tee "$OUT_DIR/rank_all.log"

# Generate latency report
echo "Generating latency report..."
python3 << EOF
import json
import os
from pathlib import Path

out_dir = Path("$OUT_DIR")
report = {
    "timestamp": "$TIMESTAMP",
    "hardware": "",
    "candidates": {}
}

for run_dir in out_dir.glob("*_copilot"):
    cand = run_dir.name.replace("_copilot", "")
    latency_file = run_dir / "latency.json"
    if latency_file.exists():
        with open(latency_file) as f:
            report["candidates"][cand] = json.load(f)

# Detect hardware
import subprocess
try:
    result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    gpu = result.stdout.strip() if result.returncode == 0 else "Unknown"
except:
    gpu = "Unknown"

try:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                ram_kb = int(line.split()[1])
                ram_gb = ram_kb / (1024 * 1024)
                break
except:
    ram_gb = 0

report["hardware"] = f"GPU: {gpu}, RAM: {ram_gb:.1f} GB"

report_path = out_dir / f"latency_report_{TIMESTAMP}.json"
with open(report_path, "w") as f:
    json.dump(report, f, indent=2)

print(f"Latency report written to {report_path}")
EOF

echo "Done! Results in $OUT_DIR"