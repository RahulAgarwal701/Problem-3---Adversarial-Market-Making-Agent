#!/usr/bin/env bash
# Resolve the base-image tags in docker/images.env to immutable sha256 digests
# and write them back. Run once with network access, then commit the result.
set -euo pipefail

cd "$(dirname "$0")/.."
env_file="docker/images.env"
# shellcheck source=/dev/null
source "$env_file"

resolve() {
    local ref="$1" repo_digest digest
    docker pull --quiet "$ref" >/dev/null
    repo_digest="$(docker image inspect --format '{{index .RepoDigests 0}}' "$ref")"
    digest="${repo_digest##*@}"
    if [[ ! "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]; then
        echo "error: could not resolve a digest for $ref (got '$repo_digest')" >&2
        exit 1
    fi
    printf '%s' "$digest"
}

python_digest="$(resolve "$PYTHON_IMAGE")"
uv_digest="$(resolve "$UV_IMAGE")"

tmp="$(mktemp "${env_file}.XXXXXX")"
sed -e "s|^PYTHON_DIGEST=.*|PYTHON_DIGEST=${python_digest}|" \
    -e "s|^UV_DIGEST=.*|UV_DIGEST=${uv_digest}|" "$env_file" > "$tmp"
mv "$tmp" "$env_file"

echo "pinned ${PYTHON_IMAGE}@${python_digest}"
echo "pinned ${UV_IMAGE}@${uv_digest}"
