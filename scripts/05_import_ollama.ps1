# Import the fine-tuned GGUF into Ollama as "reddit-writer".
# Usage: .\scripts\05_import_ollama.ps1 -Gguf .\outputs\gguf\unsloth.Q4_K_M.gguf
param([Parameter(Mandatory=$true)][string]$Gguf)
$lines = @(
  "FROM $Gguf",
  'TEMPLATE """{{- range .Messages }}<|im_start|>{{ .Role }}',
  '{{ .Content }}<|im_end|>',
  '{{ end }}<|im_start|>assistant',
  '"""',
  'PARAMETER stop <|im_end|>',
  'PARAMETER temperature 0.9',
  'PARAMETER top_p 0.9',
  'PARAMETER repeat_penalty 1.1',
  'PARAMETER num_ctx 4096',
  'SYSTEM You write Reddit comments. Match the voice, humour, length and conventions of the target subreddit. Plain text only, no links, no usernames.'
)
Set-Content -Path Modelfile -Value $lines -Encoding UTF8
ollama create reddit-writer -f Modelfile
Write-Host "Done. Try:  ollama run reddit-writer 'Write a Reddit comment for r/AskReddit.'"
