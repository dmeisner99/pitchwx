#!/usr/bin/env bash
# Restore or save the private LIDOM data folder on its own branch of the private data repo.
#
#   DATA_URL=<git url> PITCHWX_DATA_DIR=<folder> scripts/lidom_data_store.sh restore|save
#
# The branch (lidom-data) holds one commit that is replaced on every save, so the repo's
# history does not grow. Only that branch is ever written: the data repo's default branch
# holds other data, and this script refuses to run if the two are the same.
set -euo pipefail

: "${DATA_URL:?set DATA_URL to the private data repository}"
: "${PITCHWX_DATA_DIR:?set PITCHWX_DATA_DIR to the data folder}"
branch="${DATA_BRANCH:-lidom-data}"

# Leave the pitchwx checkout before running git: actions/checkout stores that repository's
# credentials in its git config, and git would send them to the data repository instead of
# the token in DATA_URL ("Repository not found").
mkdir -p "${PITCHWX_DATA_DIR}"
PITCHWX_DATA_DIR="$(cd "${PITCHWX_DATA_DIR}" && pwd)"
cd "$(mktemp -d)"

# A failed lookup (bad token, network) must stop the job, not look like an empty store.
heads="$(git ls-remote --symref "${DATA_URL}" HEAD "refs/heads/${branch}")"
default_branch="$(sed -n 's#^ref: refs/heads/\(.*\)\tHEAD$#\1#p' <<<"${heads}")"
if [ "${branch}" = "${default_branch}" ] || [ "${branch}" = main ] || [ "${branch}" = master ]; then
  echo "Refusing to use '${branch}': it is the data repository's main branch" >&2
  exit 1
fi

case "${1:-}" in
  restore)
    if grep -q "refs/heads/${branch}$" <<<"${heads}"; then
      work="$(mktemp -d)"
      git clone -q --depth 1 --single-branch --branch "${branch}" "${DATA_URL}" "${work}"
      cp -R "${work}/data_private/." "${PITCHWX_DATA_DIR}/"
      echo "Restored private data from branch ${branch}"
    else
      echo "Branch ${branch} does not exist yet; starting empty"
    fi
    ;;
  save)
    work="$(mktemp -d)"
    git init -q "${work}"
    mkdir "${work}/data_private"
    cp -R "${PITCHWX_DATA_DIR}/." "${work}/data_private/"
    cd "${work}"
    git config user.name "github-actions[bot]"
    git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
    git add -A data_private
    git commit -q -m "LIDOM private data $(date -u +%FT%TZ)"
    git push -q --force "${DATA_URL}" "HEAD:refs/heads/${branch}"
    echo "Saved private data to branch ${branch}"
    ;;
  *)
    echo "usage: $0 restore|save" >&2
    exit 2
    ;;
esac
