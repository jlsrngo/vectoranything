#!/usr/bin/env bash
set -euo pipefail

# Download SHA-256-verified VectorAnything ONNX models from GitHub Release `models-v1`.
# Usage:
#   ./scripts/download_models.sh          # all permissive models (~365 MiB)
#   ./scripts/download_models.sh --lite   # skips heavy Restore1x (187 MiB) & StoriaFont (62 MiB)

MODE="all"
if [[ "${1:-}" == "--lite" ]]; then
  MODE="lite"
elif [[ "${1:-}" == "--all" || -z "${1:-}" ]]; then
  MODE="all"
else
  echo "Usage: $0 [--all|--lite]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MANIFEST="${REPO_ROOT}/models_manifest.json"

if [[ ! -f "${MANIFEST}" ]]; then
  echo "Manifest not found: ${MANIFEST}" >&2
  exit 1
fi

python3 - "${MANIFEST}" "${REPO_ROOT}" "${MODE}" <<'PY'
import hashlib, json, os, sys, urllib.request

manifest_path, repo_root, mode = sys.argv[1], sys.argv[2], sys.argv[3]
with open(manifest_path, "r", encoding="utf-8") as f:
    manifest = json.load(f)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

for asset in manifest["assets"]:
    if mode == "lite" and not asset.get("include_in_lite", False):
        print(f"skip (lite): {asset['local_path']}")
        continue
    dst = os.path.join(repo_root, asset["local_path"])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.isfile(dst) and sha256_file(dst) == asset["sha256"]:
        print(f"ok (cached): {asset['local_path']}")
        continue
    url = asset["download_url"]
    tmp = dst + ".part"
    print(f"downloading: {asset['release_asset']} -> {asset['local_path']} ({asset['size_bytes']/1024/1024:.2f} MiB)")
    urllib.request.urlretrieve(url, tmp)
    got = sha256_file(tmp)
    if got != asset["sha256"]:
        os.remove(tmp)
        raise SystemExit(f"SHA-256 mismatch for {asset['release_asset']}: expected {asset['sha256']}, got {got}")
    os.replace(tmp, dst)
    print(f"verified: {asset['local_path']}")
PY

echo "Done (${MODE}). Models are ready under ${REPO_ROOT}/models/"
