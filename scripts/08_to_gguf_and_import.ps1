# Convert a merged Hugging Face checkpoint to GGUF with llama.cpp's converter and import it into Ollama.
# Usage: .\scripts\08_to_gguf_and_import.ps1 -Merged .\outputs\local_lora\merged -Name reddit-writer-small
param(
  [string]$Merged = ".\outputs\local_lora\merged",
  [string]$Name = "reddit-writer-small",
  [string]$Quant = "q8_0"          # f16 | q8_0 (convert.py supports these without a separate quantize step)
)
$ErrorActionPreference = "Stop"
$tools = ".\tools"
if (-not (Test-Path "$tools\llama.cpp\convert_hf_to_gguf.py")) {
  New-Item -ItemType Directory -Force $tools | Out-Null
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$tools\llama.cpp"
}
$gguf = ".\outputs\$Name.$Quant.gguf"
uv run python "$tools\llama.cpp\convert_hf_to_gguf.py" $Merged --outfile $gguf --outtype $Quant
$lines = @(
  "FROM $gguf",
  'PARAMETER temperature 0.9',
  'PARAMETER top_p 0.9',
  'PARAMETER repeat_penalty 1.1',
  'PARAMETER num_ctx 2048',
  'SYSTEM You write Reddit comments. Match the voice, humour, length and conventions of the target subreddit. Plain text only, no links, no usernames.'
)
Set-Content -Path ".\outputs\Modelfile.$Name" -Value $lines -Encoding UTF8
ollama create $Name -f ".\outputs\Modelfile.$Name"
Write-Host "Imported. Try:  ollama run $Name 'Write a Reddit comment for r/AskReddit.'"
