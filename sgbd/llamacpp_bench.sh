#!/bin/zsh
# Compare with llama.cpp on the same model (Ollama's Q4_K_M GGUF of Qwen3-30B-A3B), weights mmapped
# from SSD. A watchdog kills the run if free memory drops under 8% (the Ollama attempt exhausted swap).
GGUF=~/.ollama/models/blobs/sha256-58574f2e94b99fb9e4391408b57e5aeaaaec10f6384e9a699fc2cb43a5c8eabf
LOG=${0:A:h}/../data/qwen3/llamacpp.log
: > $LOG
run() {
  echo "== $1" >> $LOG
  shift
  llama-bench -m $GGUF -p 0 -n 64 -r 1 "$@" >> $LOG 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    free=$(memory_pressure | awk '/free percentage/ {gsub("%","",$5); print $5}')
    if [ "$free" -lt 8 ]; then
      kill $pid; echo "STOPPED by watchdog: free memory ${free}%" >> $LOG
    fi
    sleep 2
  done
}
run "Metal, all layers on GPU (mmap)" -ngl 99
run "Metal, experts on CPU via mmap (--n-cpu-moe 48)" -ngl 99 --n-cpu-moe 48
echo done >> $LOG
