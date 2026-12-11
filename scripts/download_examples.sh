#!/bin/bash
# Download the example scenes of the project page (~1.8 GB for all 7) from Hugging Face into examples/scenes/.
# Each scene comes with its frames, our reconstruction (recon/), Gemma's boxes (proposals/boxes.json), its categories,
# the config overrides of its run (recipe.txt) and the expected result (expected/), so scripts/run_examples.sh can
# reproduce the page without running Gemma or the reconstruction.
#   bash scripts/download_examples.sh                      # all scenes
#   bash scripts/download_examples.sh Harbor Dumplings     # only these (Cattle ChineseGarden Dumplings GraspNet
#                                                          #   Hangyodon Harbor ViolinShop)
# EXAMPLES_DIR changes the destination folder; OBMAP_EXAMPLES_REPO the Hugging Face dataset repo.
set -e
cd "$(dirname "$0")/.."
REPO=${OBMAP_EXAMPLES_REPO:-YutongGoose/multicut-3dobjmap-examples}
DST=${EXAMPLES_DIR:-examples/scenes}
mkdir -p "$DST"
echo "downloading the example scenes ${*:-(all)} from huggingface.co/datasets/$REPO into $DST"
python - "$REPO" "$DST" "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, dst, names = sys.argv[1], sys.argv[2], sys.argv[3:]
patterns = ['index.html'] + [f'{n}/*' for n in names] if names else None   # '*' also matches '/' here
snapshot_download(repo, repo_type='dataset', local_dir=dst, allow_patterns=patterns)
EOF
echo "done. Next: bash scripts/run_examples.sh   (or open $DST/index.html for the expected pages)"
