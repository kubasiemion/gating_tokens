#!/usr/bin/env bash
# Incrementally copy every README* under experiments/ to the Windows Documents folder,
# preserving the directory structure. Only new or modified files are transferred.
# Usage: ./sync_readmes.sh [-n]   (-n = dry run)
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${DEST:-/mnt/c/Users/kuba/Documents/SDExperiments/experiments}"
DRY=()
[[ "${1:-}" == "-n" ]] && DRY=(--dry-run)

mkdir -p "$DEST"

# -r recurse, -t keep mtimes (needed for change detection); no perms/owner on drvfs.
# --modify-window=2 absorbs NTFS timestamp rounding.
rsync -rtv --modify-window=2 --prune-empty-dirs "${DRY[@]}" \
  --include='*/' --include='[Rr][Ee][Aa][Dd][Mm][Ee]*' --exclude='*' \
  --exclude='.git/' --exclude='node_modules/' --exclude='.venv/' --exclude='venv/' --exclude='checkpoints/' \
  "$SRC/" "$DEST/"
