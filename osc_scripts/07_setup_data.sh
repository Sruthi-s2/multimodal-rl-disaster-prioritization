#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tar -xf "$PROJECT_DIR/data/train_images_labels_targets.tar" -C "$PROJECT_DIR/data/raw/train"
echo "✓ Done."
