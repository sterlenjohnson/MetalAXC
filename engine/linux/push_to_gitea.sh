#!/usr/bin/env bash
# Push the record and the fork to the Gitea, with the upstream push disabled.
#
#   ./push_to_gitea.sh <token>
#
# The token is a Gitea personal access token (the instance is v1.26.4).  It is
# used for this run only: it goes into the credential store, which git reads for
# the push, and it is not written into any repository's config.
#
# The llama.cpp trees' github remote has been renamed to "upstream" and its
# PUSH url disabled, so nothing in this repository can reach ggml-org by
# accident: the only push target is https://git.sterl.xyz/Sterl/llama.cpp.git.
set -u
TOKEN=${1:-}
if [ -z "$TOKEN" ]; then
    echo "usage: $0 <gitea-token>"
    exit 1
fi

CRED=~/.git-credentials
chmod 600 "$CRED"
# keep any other entries, replace ours
tmp=$(mktemp)
grep -v 'git\.sterl\.xyz' "$CRED" 2>/dev/null > "$tmp" || true
echo "https://Sterl:${TOKEN}@git.sterl.xyz" >> "$tmp"
mv "$tmp" "$CRED"
chmod 600 "$CRED"

push_one() {   # $1 = the repo, $2.. = the branches
    local repo=$1; shift
    echo "== $repo"
    cd "$repo" || return 1
    git remote -v | sed 's/^/   /'
    for br in "$@"; do
        if git rev-parse --verify "$br" >/dev/null 2>&1; then
            echo "   -> $br"
            git push origin "$br" 2>&1 | sed 's/^/      /' | tail -4
        fi
    done
}

push_one /home/sterl/Projects/intel-mac-llama main
push_one "$HOME/llama.cpp" vk-rdna1-kernels vk-rdna1-ctx

echo
echo "== the upstream push is disabled; verify it cannot reach github:"
git -C "$HOME/llama.cpp" remote get-url --push upstream
git -C "$HOME/llama.cpp" push --dry-run upstream vk-rdna1-kernels 2>&1 | sed 's/^/   /' | head -2
