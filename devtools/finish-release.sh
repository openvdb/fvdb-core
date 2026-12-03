#!/usr/bin/env bash
# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
# Finish a release: tag, create adopt branch, open adopt PR, create GitHub Release.
# Works for both minor releases (PATCH == 0) and hotfix releases (PATCH > 0).
# Hotfix releases skip the adopt branch -- changes are not merged back into main --
# and instead open a PR that updates the stable docs version on main.
#
# Usage: ./devtools/finish-release.sh <version> [options]
# Example: ./devtools/finish-release.sh 0.4.0 --remote upstream
#          ./devtools/finish-release.sh 0.4.1  (hotfix release)

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" \
    || { echo "error: must be run from inside a git repository" >&2; exit 1; }

# --- defaults ----------------------------------------------------------------
REMOTE="upstream"
DRY_RUN=false
NO_PUSH=false
NO_PR=false

# --- helpers ------------------------------------------------------------------
usage() {
    cat <<EOF
Usage: $(basename "$0") <version> [options]

Finish a release by tagging the release branch and creating a GitHub Release.
For minor releases (PATCH == 0), also creates an adopt branch to reconcile
versions and merge release work back into main. Hotfix releases (PATCH > 0)
skip the adopt branch since fixes should already be on main or are specific
to the release branch; instead they open a PR updating the stable docs
version on main when the hotfix is the newest release.

Before tagging, checks that the release branch's docs match what
update-doc-versions.sh would write for this version, so the tag that Read the
Docs builds /en/stable/ from has correct install commands.

Arguments:
  <version>       Release version in MAJOR.MINOR.PATCH format (e.g. 0.4.0)
                  Use PATCH > 0 for hotfix releases (e.g. 0.4.1)

Options:
  --remote NAME   Git remote to push to (default: upstream)
  --dry-run       Print what would happen without making changes
  --no-push       Skip git push and GitHub operations (for testing)
  --no-pr         Skip PR close/create and GitHub Release (for testing)
  -h, --help      Show this help message
EOF
}

die() { echo "error: $*" >&2; exit 1; }

log() { echo "==> $*"; }

run() {
    if $DRY_RUN; then
        echo "[dry-run] $*"
    else
        "$@"
    fi
}

release_branch_suffix() {
    local ver="$1"
    local major minor _patch
    IFS='.' read -r major minor _patch <<< "$ver"
    echo "${major}.${minor}"
}

assert_branch_current() {
    local branch="$1"
    local remote_ref="$REMOTE/$branch"
    if ! git show-ref --verify --quiet "refs/remotes/$remote_ref"; then
        die "$branch not found on $REMOTE; push it first"
    fi
    local local_rev remote_rev
    local_rev="$(git rev-parse --short "$branch")"
    remote_rev="$(git rev-parse --short "$remote_ref")"
    if [[ "$local_rev" != "$remote_rev" ]]; then
        die "$branch ($local_rev) differs from $remote_ref ($remote_rev); pull or reset first"
    fi
}

get_version_from_ref() {
    local ref="$1"
    git show "${ref}:pyproject.toml" | grep '^version = ' | sed 's/^version = "\(.*\)"/\1/'
}

set_version() {
    local new_version="$1"
    sed -i "s/^version = \".*\"/version = \"${new_version}\"/" "$REPO_ROOT/pyproject.toml"
}

get_doc_version_from_ref() {
    local ref="$1"
    git show "${ref}:docs/conf.py" 2>/dev/null \
        | grep '^fvdb_core_stable_version = ' \
        | sed 's/^fvdb_core_stable_version = "\(.*\)"/\1/' || true
}

# True when $1 is a strictly newer MAJOR.MINOR.PATCH than $2 (or $2 is empty).
version_gt() {
    [[ -z "$2" ]] && return 0
    [[ "$1" != "$2" && "$(printf '%s\n%s\n' "$1" "$2" | sort -V | tail -n1)" == "$1" ]]
}

# Run update-doc-versions.sh for this release against the working tree,
# reading the released torch/CUDA/Python versions from $1 if it exists.
update_docs() {
    local versions_json="$1"
    local args=("$VERSION")
    [[ -f "$versions_json" ]] && args+=(--versions-json "$versions_json")
    "$DOC_SCRIPT" "${args[@]}"
}

# --- argument parsing ---------------------------------------------------------
VERSION=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --remote)   REMOTE="$2"; shift 2 ;;
        --dry-run)  DRY_RUN=true; shift ;;
        --no-push)  NO_PUSH=true; shift ;;
        --no-pr)    NO_PR=true; shift ;;
        -h|--help)  usage; exit 0 ;;
        -*)         die "unknown option: $1" ;;
        *)
            [[ -z "$VERSION" ]] || die "unexpected argument: $1"
            VERSION="$1"; shift
            ;;
    esac
done

[[ -n "$VERSION" ]] || { usage; die "version argument is required"; }
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "version must be MAJOR.MINOR.PATCH (got: $VERSION)"

# --- derived values -----------------------------------------------------------
BRANCH_SUFFIX="$(release_branch_suffix "$VERSION")"
RELEASE_BRANCH="release/v${BRANCH_SUFFIX}"
TAG="v${VERSION}"

_PATCH="${VERSION##*.}"
IS_HOTFIX=false
[[ "$_PATCH" -gt 0 ]] && IS_HOTFIX=true

if ! $IS_HOTFIX; then
    ADOPT_BRANCH="adopt/v${BRANCH_SUFFIX}"
else
    DOCS_BRANCH="docs/stable-version-${VERSION}"
fi

# The checkouts below replace the working tree, and the release branch may
# carry an older update-doc-versions.sh (or none), so run a saved copy.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_FINISH_TMPDIR="$(mktemp -d)"
trap 'rm -rf "$_FINISH_TMPDIR"' EXIT
DOC_SCRIPT="$_FINISH_TMPDIR/update-doc-versions.sh"
cp "$SCRIPT_DIR/update-doc-versions.sh" "$DOC_SCRIPT"
chmod +x "$DOC_SCRIPT"

# --- pre-flight checks -------------------------------------------------------
cd "$REPO_ROOT"

log "Release version:     $VERSION"
log "Release branch:      $RELEASE_BRANCH"
if ! $IS_HOTFIX; then
    log "Adopt branch:        $ADOPT_BRANCH"
else
    log "Mode:                hotfix (no adopt branch)"
fi
log "Tag:                 $TAG"
log "Remote:              $REMOTE"
echo ""

if ! $DRY_RUN; then
    if ! git diff --quiet || ! git diff --cached --quiet; then
        die "working tree is not clean; commit or stash changes first"
    fi

    if ! git show-ref --verify --quiet "refs/heads/$RELEASE_BRANCH"; then
        die "branch $RELEASE_BRANCH does not exist locally"
    fi

    if ! $NO_PUSH; then
        log "Fetching $REMOTE..."
        git fetch "$REMOTE"
        assert_branch_current "$RELEASE_BRANCH"
        assert_branch_current main
    fi

    if git rev-parse "$TAG" >/dev/null 2>&1; then
        die "tag $TAG already exists"
    fi

    if ! $IS_HOTFIX; then
        if git show-ref --verify --quiet "refs/heads/$ADOPT_BRANCH"; then
            die "branch $ADOPT_BRANCH already exists; delete it first if re-running"
        fi
    elif git show-ref --verify --quiet "refs/heads/$DOCS_BRANCH"; then
        die "branch $DOCS_BRANCH already exists; delete it first if re-running"
    fi
fi

# --- verify publish workflow passed -------------------------------------------
if ! $DRY_RUN && ! $NO_PR; then
    REPO_SLUG="$(gh repo view --json nameWithOwner -q .nameWithOwner)"
    log "Checking publish workflow status on $RELEASE_BRANCH..."
    LATEST_CONCLUSION="$(gh run list \
        --repo "$REPO_SLUG" \
        --workflow=publish.yml \
        --branch="$RELEASE_BRANCH" \
        --limit=1 \
        --json conclusion \
        -q '.[0].conclusion // "none"' 2>/dev/null || echo "none")"

    if [[ "$LATEST_CONCLUSION" == "success" ]]; then
        log "Publish workflow passed on $RELEASE_BRANCH"
    elif [[ "$LATEST_CONCLUSION" == "none" ]]; then
        echo "WARNING: No publish workflow runs found for $RELEASE_BRANCH" >&2
        read -p "Continue without publish verification? [y/N] " confirm
        [[ "$confirm" =~ ^[Yy]$ ]] || die "aborted"
    else
        echo "WARNING: Latest publish workflow on $RELEASE_BRANCH concluded: $LATEST_CONCLUSION" >&2
        read -p "Continue despite workflow status? [y/N] " confirm
        [[ "$confirm" =~ ^[Yy]$ ]] || die "aborted"
    fi
fi

# --- tag the release ----------------------------------------------------------
log "Checking out $RELEASE_BRANCH..."
run git checkout "$RELEASE_BRANCH"

# --- verify the docs on the release branch are up to date ---------------------
log "Checking docs on $RELEASE_BRANCH match the $VERSION release..."
if ! $DRY_RUN; then
    update_docs "$REPO_ROOT/.github/versions.json" >/dev/null
    if ! git diff --quiet; then
        STALE_FILES="$(git diff --name-only | tr '\n' ' ')"
        git checkout -- .
        git checkout main >/dev/null 2>&1 || true
        die "docs on $RELEASE_BRANCH are out of date for $VERSION ($STALE_FILES)." \
            "Run 'devtools/update-doc-versions.sh $VERSION --versions-json .github/versions.json'" \
            "on $RELEASE_BRANCH, merge the result, wait for the publish workflow, and re-run."
    fi
fi

log "Creating signed tag $TAG..."
if ! $DRY_RUN; then
    git tag -s -m "Release $TAG" "$TAG"
fi

# --- push tag -----------------------------------------------------------------
if $NO_PUSH || $DRY_RUN; then
    log "Skipping push"
else
    log "Pushing tag $TAG to $REMOTE..."
    git push "$REMOTE" "$TAG"
fi

# --- create adopt branch with version fixup (minor releases only) -------------
if ! $IS_HOTFIX; then
    log "Creating $ADOPT_BRANCH from $RELEASE_BRANCH..."
    run git checkout -b "$ADOPT_BRANCH" "$RELEASE_BRANCH"

    if ! $DRY_RUN; then
        MAIN_VERSION="$(get_version_from_ref main)"
        log "Setting version to $MAIN_VERSION (from main) on $ADOPT_BRANCH..."
        set_version "$MAIN_VERSION"
        git add pyproject.toml
        git commit -s -S -m "Set version to $MAIN_VERSION for merge into main"
    fi

    if $NO_PUSH || $DRY_RUN; then
        log "Skipping adopt branch push"
    else
        log "Pushing $ADOPT_BRANCH to $REMOTE..."
        git push "$REMOTE" "$ADOPT_BRANCH"
    fi
fi

# --- hotfix: update the stable docs version on main ---------------------------
# Minor releases reach main through the adopt branch. Hotfixes have no adopt
# branch, so put the docs update on its own branch off main -- but only when the
# hotfix is newer than what main's docs already show, so a hotfix of an older
# series never moves main's install commands backwards.
DOCS_PR=false
if $IS_HOTFIX && ! $DRY_RUN; then
    MAIN_DOC_VERSION="$(get_doc_version_from_ref main)"
    if git cat-file -e main:docs/conf.py 2>/dev/null && version_gt "$VERSION" "$MAIN_DOC_VERSION"; then
        log "Creating $DOCS_BRANCH from main (docs at ${MAIN_DOC_VERSION:-unset})..."
        git checkout -b "$DOCS_BRANCH" main
        TAG_VERSIONS_JSON="$_FINISH_TMPDIR/release-versions.json"
        git show "${TAG}:.github/versions.json" > "$TAG_VERSIONS_JSON" 2>/dev/null || rm -f "$TAG_VERSIONS_JSON"
        update_docs "$TAG_VERSIONS_JSON"
        if git diff --quiet; then
            log "Docs on main already match $VERSION"
            git checkout main
            git branch -D "$DOCS_BRANCH"
        else
            git add -u -- pyproject.toml docs
            git commit -s -S -m "Update doc stable version to $VERSION"
            DOCS_PR=true
            if $NO_PUSH; then
                log "Skipping $DOCS_BRANCH push"
            else
                log "Pushing $DOCS_BRANCH to $REMOTE..."
                git push "$REMOTE" "$DOCS_BRANCH"
            fi
        fi
    else
        log "Docs on main already at ${MAIN_DOC_VERSION:-unset}; not updating for $VERSION"
    fi
fi

# --- close release PR, open adopt PR, create GitHub Release -------------------
if $NO_PR || $DRY_RUN; then
    log "Skipping PR operations and GitHub Release"
else
    REPO_SLUG="$(gh repo view --json nameWithOwner -q .nameWithOwner)"

    log "Finding release PR..."
    PR_NUMBER="$(gh pr list \
        --repo "$REPO_SLUG" \
        --head "$RELEASE_BRANCH" \
        --base main \
        --state open \
        --json number \
        -q '.[0].number')"

    if [[ -n "$PR_NUMBER" ]]; then
        log "Closing release PR #${PR_NUMBER}..."
        if $IS_HOTFIX; then
            CLOSE_COMMENT="Closed by finish-release.sh. Hotfix $TAG released; changes are not merged back into main."
        else
            CLOSE_COMMENT="Closed by finish-release.sh. Release changes will be merged via $ADOPT_BRANCH."
        fi
        gh pr close "$PR_NUMBER" \
            --repo "$REPO_SLUG" \
            --comment "$CLOSE_COMMENT"
    else
        log "No open release PR found from $RELEASE_BRANCH to main (skipping close)"
    fi

    if ! $IS_HOTFIX; then
        log "Creating PR from $ADOPT_BRANCH to main..."

        ADOPT_PR_BODY="$(cat <<EOF
## Adopt release v${VERSION}

Merge release changes from \`${RELEASE_BRANCH}\` into \`main\` via the
\`${ADOPT_BRANCH}\` branch. The version in \`pyproject.toml\` has been set to
the current \`main\` development version to avoid conflicts.

**Tag:** \`${TAG}\`

This PR replaces the original release PR${PR_NUMBER:+ (#${PR_NUMBER})} which was
closed because \`${RELEASE_BRANCH}\` intentionally carries a different version
string (\`${VERSION}\`) than \`main\`.

### To merge

Merge this PR once CI passes. Use a **merge commit** (not squash) to preserve
the release branch history on \`main\`.
EOF
)"

        gh pr create \
            --repo "$REPO_SLUG" \
            --base main \
            --head "$ADOPT_BRANCH" \
            --title "Adopt release v${VERSION}" \
            --body "$ADOPT_PR_BODY"
    fi

    log "Creating GitHub Release $TAG..."
    gh release create "$TAG" \
        --repo "$REPO_SLUG" \
        --title "Release $TAG" \
        --generate-notes

    if $DOCS_PR; then
        log "Creating PR from $DOCS_BRANCH to main..."
        gh pr create \
            --repo "$REPO_SLUG" \
            --base main \
            --head "$DOCS_BRANCH" \
            --title "Update doc stable version to ${VERSION}" \
            --body "Update the stable install metadata in the docs on \`main\` to the \`${TAG}\` hotfix release, using \`devtools/update-doc-versions.sh\` with the tag's \`.github/versions.json\`. Opened by \`finish-release.sh\`. Merging rebuilds \`/en/latest/\`; \`/en/stable/\` is built from the tag."
    fi
fi

# --- switch back to main ------------------------------------------------------
log "Switching back to main..."
run git checkout main

echo ""
log "Done. Release $TAG tagged."
if ! $NO_PR && ! $DRY_RUN; then
    log "Next steps:"
    log "  1. Wait for the publish workflow (triggered by the GitHub Release)"
    if $IS_HOTFIX; then
        if $DOCS_PR; then
            log "  2. Merge the docs PR from $DOCS_BRANCH once CI passes"
        fi
    else
        log "  2. Merge the adopt PR from $ADOPT_BRANCH once CI passes"
        log "     Use 'Create a merge commit' (not squash) to preserve release branch history"
    fi
fi
