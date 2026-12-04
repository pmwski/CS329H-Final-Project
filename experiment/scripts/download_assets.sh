#!/usr/bin/env bash
# downloads the pinned data + PLUS weights into data/ and weights/ (sha256-checked). qwen downloads itself on first use
#   bash experiment/scripts/download_assets.sh
# then from experiment/:
#   python -I scripts/newdata_prep.py arena     ../data/raw/arena-human-preference-55k ../runs/prism-pairwise-v1/newdata/arena
#   python -I scripts/newdata_prep.py multipref ../data/raw/multipref                  ../runs/prism-pairwise-v1/newdata/multipref
#   python -I scripts/newdata_prep.py openai    ../data/raw/openai_sff                 ../runs/prism-pairwise-v1/newdata/openai
#   python -I scripts/newdata_prep.py ufp2      ../data/uf-p-2                         ../runs/prism-pairwise-v1/newdata/ufp2
#   python -I scripts/newdata_prep.py ufp4      ../data/uf-p-4                         ../runs/prism-pairwise-v1/newdata/ufp4
#   python -I scripts/newdata_labels.py <ds> ../runs/prism-pairwise-v1/newdata/<ds>   # each of the 5
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
if [ -d "$HERE/.venv-main/Scripts" ]; then py="$HERE/.venv-main/Scripts/python"; else py="$HERE/.venv-main/bin/python"; fi
py="${PY:-$py}"
cd "$(dirname "$HERE")"

check(){ echo "$2  $1" | sha256sum -c --quiet - || { echo "sha256 mismatch: $1" >&2; exit 1; }; }
gd(){ #google drive file id -> path, skipped if already there, always hash-checked
  [ -f "$2" ] || { mkdir -p "$(dirname "$2")"; "$py" -c "import sys,gdown; gdown.download(id=sys.argv[1],output=sys.argv[2])" "$1" "$2"; }
  check "$2" "$3"; }
hf(){ #hugging face dataset at a fixed commit (the commit pins the content)
  "$py" -c "import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1],repo_type='dataset',revision=sys.argv[2],local_dir=sys.argv[3],allow_patterns=sys.argv[4:] or None)" "$@"; }

# PLUS release (github.com/nam630/pluralistic_user_summary_public, commit 0f99332f): PRISM split, the released PRISM
# summarizer, UF-P2 / UF-P4
gd 1FhhvVjEGz3QtzOXzeu6w_W8Qwl64YW5D data/prism/plus/train.jsonl 99b2c2a1e73daf93bebda69e452dfc0e25d6eff5fedae39c23e2de549ecba788
gd 1XwBkXwH3tNtaBN4TgZNskTc9gHk__Tbi data/prism/plus/test.jsonl aea201fa3035f5054e354ef95b15fbcf33d1ee078c80478174c145506896b9dd
gd 1YvDr9rCFV0fGfA7mavGnC7uDT1MnO2ff data/uf-p-2/train.jsonl 26c3ce0f5d41456d6975ea0fd32695ef19aa1935184dfdc75e95b5dc39dc55ef
gd 1S7nHXfe3oTVNz8GTjXPiVi-x-XGUXkQG data/uf-p-2/test.jsonl 4f0ab1a67163f68be1ac7ebaa630f2479223167cd65c228c2e82cf66d999a2a3
gd 1QdEEHoTWYkSWomK2pNnu6i1j6H3O2DW9 data/uf-p-4/train.jsonl d926b7cfa1ea8515ccf3831a9139438cd725bc93fa30963ce829861ccb4c7281
gd 1fCxuMbXSQ0w4jNo_4BKYR51WBwbyepRk data/uf-p-4/test.jsonl 6fe3f87511d63270aa43ffd97e95418b951107d9947fdee2809f30fab299ff6f
gd 1CB2Co4uK4t7Q7Rm0lhPmNHKZbO1ZHP8t weights/plus/prism_summarizer.zip 70fa3f542e50dbc0838c4b4458600d9675a20495afa61d464c86a7e4c1ca6996
A=weights/plus/prism_summarizer/eps0ppo_0602_v0_actor
[ -d "$A" ] || "$py" -m zipfile -e weights/plus/prism_summarizer.zip weights/plus/prism_summarizer/
check "$A/model-00001-of-00002.safetensors" 635cec6eeb37aab2869fef3b8a6bcf32a977913d5aff135c534d26630d474f12
check "$A/model-00002-of-00002.safetensors" 0fd27473b021568286c58c045df955bf55f4f0043d59b70dde3254280a4d3e5a

# hugging face datasets, at the commits we downloaded
hf HannahRoseKirk/prism-alignment 18ab5cfb37456f4ec8cbc00212ce54cf7b1239f6 data/prism/raw
mkdir -p sources && echo 18ab5cfb37456f4ec8cbc00212ce54cf7b1239f6 > sources/prism-revision.txt #build-benchmark checks this pin
hf lmarena-ai/arena-human-preference-55k 18c298340948c0e7f7727399fd459cca6ce0ca6f data/raw/arena-human-preference-55k
hf allenai/multipref 12910233a0238a997ebe425656e9dfed7b0ff031 data/raw/multipref
hf openai/summarize_from_feedback a4d82a1068e43c8edee69c452a7e763722bd5496 data/raw/openai_sff "comparisons/*" #parquet export
echo "assets ready"
