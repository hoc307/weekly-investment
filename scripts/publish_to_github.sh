#!/usr/bin/env bash
# Create github.com/<user>/weekly-investment and push this project.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! gh auth status >/dev/null 2>&1; then
  echo "GitHub CLI not authenticated. Run:"
  echo "  gh auth login --hostname github.com --git-protocol https --web"
  exit 1
fi

REPO_NAME="${1:-weekly-investment}"
VISIBILITY="${2:-public}"

if gh repo view "$REPO_NAME" >/dev/null 2>&1; then
  echo "Repo already exists: $(gh repo view "$REPO_NAME" --json url -q .url)"
  URL=$(gh repo view "$REPO_NAME" --json url -q .url)
  git remote remove origin 2>/dev/null || true
  git remote add origin "${URL}.git"
  BRANCH=$(git branch --show-current)
  git push -u origin "$BRANCH"
  echo "Pushed $BRANCH to $URL"
  exit 0
fi

gh repo create "$REPO_NAME" --"$VISIBILITY" \
  --description "HK\$10k/month US stock RASM investment pipeline" \
  --source=. --remote=origin --push

echo "Created and pushed."
gh repo view "$REPO_NAME" --json url -q .url
