#!/usr/bin/env bash
# Create a GitHub release for agent_ai and upload the GGUF model.
#
# Usage:
#   export GITHUB_TOKEN=ghp_xxx        # token with repo scope (classic) or Contents+Metadata (fine-grained)
#   ./release_gguf.sh
#
# Produces: https://github.com/Nux-Lang/agent_ai/releases/tag/v0.2-gguf
set -euo pipefail

OWNER=Nux-Lang
REPO=agent_ai
TAG=v0.2-gguf
ASSET=model_gguf.gguf

: "${GITHUB_TOKEN:?Set GITHUB_TOKEN first}"
command -v curl >/dev/null || { echo "curl required"; exit 1; }
command -v python3 >/dev/null || { echo "python3 required"; exit 1; }
[ -f "$ASSET" ] || { echo "$ASSET not found — run 'python export_gguf.py' first"; exit 1; }

AUTH="Authorization: Bearer $GITHUB_TOKEN"
API=https://api.github.com

# 1. get the release id if it exists, otherwise create it
existing_id=$(curl -s -o /tmp/rel.json -w "%{http_code}" -H "$AUTH" "$API/repos/$OWNER/$REPO/releases/tags/$TAG" >/dev/null; \
  python3 -c 'import json,sys
try:
    print(json.load(open("/tmp/rel.json"))["id"])
except Exception:
    print("")')

if [ -z "$existing_id" ]; then
  body=$(python3 <<'PYEOF'
import json
body = (
    "GGUF export of the trained nano code model (3.75M params, arch=gpt2, F32).\n\n"
    "- Checkpoint: iter 9287, eval loss 2.222 (started at 6.99)\n"
    "- Vocab: 1024 byte-level BPE (768 merges), context 256\n"
    "- Load with llama.cpp / llama-cpp-python / LM Studio\n\n"
    "```bash\n"
    "pip install llama-cpp-python\n"
    "python -c \"from llama_cpp import Llama; l=Llama(model_path='model_gguf.gguf', "
    "vocab_size=1024, n_ctx=256, add_bos_token=False); "
    "print(l.create_completion('def ', max_tokens=64, temperature=0.8, top_k=40)['choices'][0]['text'])\"\n"
    "```\n\n"
    "See GGUF.md in the repository for export details."
)
print(json.dumps({
    "tag_name": "v0.2-gguf",
    "target_commitish": "main",
    "name": "agent_ai nano code-GPT - GGUF build",
    "body": body,
    "draft": False,
    "prerelease": False,
}))
PYEOF
)
  curl -sf -X POST -H "$AUTH" -H "Content-Type: application/json" \
    "$API/repos/$OWNER/$REPO/releases" -d "$body" > /tmp/rel.json
  existing_id=$(python3 -c 'import json; print(json.load(open("/tmp/rel.json"))["id"])')
  echo "created release id $existing_id"
else
  echo "release exists, id $existing_id"
fi

# 2. upload the GGUF asset
echo "uploading $ASSET ($(stat -c%s "$ASSET") bytes)..."
curl -sf -X POST -H "$AUTH" -H "Content-Type: application/octet-stream" \
  --data-binary @"$ASSET" \
  "https://uploads.github.com/repos/$OWNER/$REPO/releases/$existing_id/assets?name=$ASSET" \
  > /tmp/asset.json
python3 -c 'import json; d=json.load(open("/tmp/asset.json")); print("uploaded:", d.get("browser_download_url", d))'

echo "Done: https://github.com/$OWNER/$REPO/releases/tag/$TAG"
