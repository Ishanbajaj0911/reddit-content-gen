#!/usr/bin/env bash
# Resume point: upload both weight files to the draft GitHub release v0.1.0 and publish it.
# Run on a good connection:   bash scripts/10_publish_release.sh
# Safe to re-run: --clobber replaces partial/stale assets; publish only happens after both uploads succeed.
set -u
cd "$(dirname "$0")/.."
GH="/c/Program Files/GitHub CLI/gh.exe"; REPO=Ishanbajaj0911/reddit-content-gen; TAG=v0.1.0
L=outputs/release_publish.log; : > "$L"
"$GH" auth status >> "$L" 2>&1 || { echo "gh is not logged in: run  \"$GH\" auth login --web"; exit 1; }

upload() {  # upload <file> <attempts>
  for i in $(seq 1 "$2"); do
    echo "upload $1 attempt $i $(date +%T)" | tee -a "$L"
    "$GH" release upload "$TAG" "$1" --repo $REPO --clobber >> "$L" 2>&1 && { echo "OK $1 $(date +%T)" | tee -a "$L"; return 0; }
    sleep 45
  done
  echo "FAILED $1" | tee -a "$L"; return 1
}

cp outputs/Modelfile.q8 outputs/Modelfile
upload outputs/Modelfile 3
upload outputs/Modelfile-light 3
upload outputs/reddit-writer.q4_k_m.gguf 8 || exit 1
upload outputs/reddit-writer.q8_0.gguf 8 || exit 1
"$GH" release edit "$TAG" --repo $REPO --draft=false --latest --notes-file outputs/release_notes_v0.1.0.md >> "$L" 2>&1 && echo "PUBLISHED $(date +%T)" | tee -a "$L"
"$GH" api repos/$REPO/releases --jq '.[] | select(.tag_name=="'"$TAG"'") | "\(.html_url) draft=\(.draft)"' | tee -a "$L"
"$GH" release view "$TAG" --repo $REPO --json assets --jq '.assets[] | "\(.name) \(.size) \(.state)"' | tee -a "$L"
