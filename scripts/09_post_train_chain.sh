#!/usr/bin/env bash
# Runs after the 1.5B QLoRA run: GGUF -> Ollama import -> smoke test -> 3-way evaluation -> app health check.
set -u
cd "$(dirname "$0")/.."
PY=./.venv/Scripts/python.exe
LOG=outputs/local_lora_1p5b/train.log
echo "[chain] waiting for training to finish $(date +%T)"
until grep -q "fine-tune exit" "$LOG" 2>/dev/null; do sleep 30; done
grep -q "fine-tune exit 0" "$LOG" || { echo "[chain] training failed, aborting"; tail -5 "$LOG"; exit 1; }
echo "[chain] training done $(date +%T)"; cat outputs/local_lora_1p5b/run.json

echo "[chain] step 8: convert to GGUF"
$PY tools/llama.cpp/convert_hf_to_gguf.py outputs/local_lora_1p5b/merged --outfile outputs/reddit-writer.q8_0.gguf --outtype q8_0 2>&1 | grep -E "INFO:hf-to-gguf:Model successfully|Error|Traceback" 
ls -la outputs/reddit-writer.q8_0.gguf || exit 1
( cd outputs && ollama create reddit-writer -f Modelfile.reddit-writer 2>&1 | tr '\r' '\n' | grep -E "success|Error" )
ollama list

echo "[chain] smoke tests"
for m in reddit-writer-small reddit-writer; do
  echo "--- $m / r/Showerthoughts ---"; ollama run $m "Write a Reddit comment for r/Showerthoughts." 2>&1 | head -4
  echo "--- $m / r/AmItheAsshole ---"; ollama run $m "Write a Reddit comment for r/AmItheAsshole that starts from this idea: 'My roommate keeps eating my food'" 2>&1 | head -6
done

echo "[chain] step 9: evaluation $(date +%T)"
$PY -I scripts/06_evaluate.py data/reddit.parquet --models qwen3.5:4b reddit-writer-small reddit-writer --n 4 \
  --subs AskReddit AmItheAsshole gaming nba politics Showerthoughts relationship_advice movies worldnews aww \
  > outputs/eval_results.md 2> outputs/eval_stderr.log
echo "[chain] evaluation exit $? $(date +%T)"; head -8 outputs/eval_results.md

echo "[chain] step 10: app health check"
$PY -m streamlit run app.py --server.headless true --server.port 8765 > outputs/app.log 2>&1 &
APP=$!; sleep 25
code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 15 http://localhost:8765/)
echo "[chain] streamlit http $code"; kill $APP 2>/dev/null
echo "[chain] ALL DONE $(date +%T)"
