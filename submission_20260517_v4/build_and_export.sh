#!/usr/bin/env bash
# build_and_export.sh — build the Docker image and export it for submission.
#
# Wraps the four steps of preparing a submittable artifact:
#   1. Pre-build sanity gate (verify_submission.sh --skip-docker, ~5 seconds)
#   2. docker build --platform linux/amd64 -t <team_id>:v<N> .
#   3. docker save <team_id>:v<N> | gzip > <team_id>_v<N>.tar.gz
#   4. Size check (rules § Pre-Submission Checklist: max 10 GB) + SHA256
#
# Usage:
#   ./build_and_export.sh <team_id> <version>
#   ./build_and_export.sh --force <team_id> <version>     # overwrite existing tar.gz
#   ./build_and_export.sh --skip-verify <team_id> <ver>   # skip pre-flight check
#
# Arguments:
#   <team_id>   The team ID registered with the organisers (e.g. team0042).
#   <version>   The submission version number, a positive integer (e.g. 3 → v3).
#
# Outputs:
#   <team_id>_v<version>.tar.gz   in this directory
#
# Exit codes:
#   0 — built and exported successfully
#   1 — a check failed (pre-flight, build, save, or size)
#   2 — argument / environment problem (bad args, no docker, no Dockerfile)

set -uo pipefail

# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
if [[ -t 1 ]]; then
  RED=$'\e[31m'; GREEN=$'\e[32m'; YELLOW=$'\e[33m'; RESET=$'\e[0m'
else
  RED=''; GREEN=''; YELLOW=''; RESET=''
fi
ok()   { printf '  %s✓%s %s\n' "$GREEN" "$RESET" "$1"; }
err()  { printf '  %s✗%s %s\n' "$RED"   "$RESET" "$1"; }
warn() { printf '  %s!%s %s\n' "$YELLOW" "$RESET" "$1"; }
section() { printf '\n%s== %s ==%s\n' "$YELLOW" "$1" "$RESET"; }
info() { printf '  %s\n' "$1"; }

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
FORCE=0
SKIP_VERIFY=0
POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --force) FORCE=1; shift ;;
    --skip-verify) SKIP_VERIFY=1; shift ;;
    -h|--help)
      sed -n '2,30p' "$0"
      exit 0
      ;;
    -*)
      printf 'Unknown flag: %s\n' "$1"; exit 2
      ;;
    *)
      POSITIONAL+=("$1"); shift
      ;;
  esac
done

if [[ ${#POSITIONAL[@]} -ne 2 ]]; then
  printf '%sUsage:%s %s [--force] [--skip-verify] <team_id> <version>\n' "$RED" "$RESET" "$0"
  printf '  example:  %s team0042 3\n' "$0"
  exit 2
fi
TEAM_ID="${POSITIONAL[0]}"
VERSION="${POSITIONAL[1]}"

# Validate team_id (rules don't define a strict format, but docker tag rules do:
# lowercase, digits, dot/dash/underscore allowed, no colon since we add one).
if [[ -z "$TEAM_ID" ]] || [[ "$TEAM_ID" == *:* ]] || [[ "$TEAM_ID" == */* ]]; then
  err "team_id must be non-empty and may not contain ':' or '/' (got: '$TEAM_ID')"
  exit 2
fi
# Validate version (must be positive integer).
if ! [[ "$VERSION" =~ ^[1-9][0-9]*$ ]]; then
  err "version must be a positive integer (got: '$VERSION')"
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG="${TEAM_ID}:v${VERSION}"
ARCHIVE="${SCRIPT_DIR}/${TEAM_ID}_v${VERSION}.tar.gz"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
filesize_bytes() {
  if command -v wc >/dev/null 2>&1; then
    wc -c < "$1" | tr -d ' '
  elif [[ "$(uname 2>/dev/null)" == "Darwin" ]]; then
    stat -f%z "$1"
  else
    stat -c%s "$1"
  fi
}
sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d' ' -f1
  else
    python -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$1"
  fi
}
human_size() {
  # Render a byte count as `<X.XX> GB / <Y.YY> GiB`. Uses awk for portability.
  awk -v b="$1" 'BEGIN { printf "%.2f GB (decimal) / %.2f GiB (binary)", b/1e9, b/(1024*1024*1024) }'
}

# ---------------------------------------------------------------------------
# Pre-flight: confirm Dockerfile + docker are present, archive doesn't already exist
# ---------------------------------------------------------------------------
section "Pre-flight"

if [[ ! -f "${SCRIPT_DIR}/Dockerfile" ]]; then
  err "Dockerfile not found at ${SCRIPT_DIR}/Dockerfile"
  exit 2
fi
ok "Dockerfile present"

if ! command -v docker >/dev/null 2>&1; then
  err "docker not on PATH (install Docker Desktop)"
  exit 2
fi
ok "docker available ($(docker --version 2>/dev/null))"

if [[ -f "$ARCHIVE" ]]; then
  if [[ $FORCE -eq 1 ]]; then
    warn "archive already exists, will overwrite: $ARCHIVE"
  else
    err "archive already exists: $ARCHIVE"
    info "the rules say a previously-submitted version number cannot be reused"
    info "pass --force to overwrite locally (and pick a fresh version for the actual submission)"
    exit 1
  fi
fi
ok "target archive path: $ARCHIVE"

# Sanity gate: run the Python pre-flight from verify_submission.sh. ~5 seconds.
if [[ $SKIP_VERIFY -eq 1 ]]; then
  warn "skipping pre-build sanity gate (--skip-verify)"
elif [[ -x "${SCRIPT_DIR}/verify_submission.sh" ]]; then
  info "running verify_submission.sh --skip-docker as a pre-build gate"
  if "${SCRIPT_DIR}/verify_submission.sh" --skip-docker >/tmp/build_verify.log 2>&1; then
    ok "pre-build sanity gate passed (4/4 Python checks)"
  else
    err "pre-build sanity gate failed (see /tmp/build_verify.log)"
    tail -20 /tmp/build_verify.log | sed 's/^/    /'
    info "fix the failure or rerun with --skip-verify to bypass (not recommended)"
    exit 1
  fi
else
  warn "verify_submission.sh not found or not executable — skipping pre-build gate"
fi

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
section "Build image"
info "tag:      $TAG"
info "platform: linux/amd64"
info "context:  $SCRIPT_DIR"
info "log:      /tmp/build_image.log"

t_start=$(date +%s)
if docker build --platform linux/amd64 -t "$TAG" "$SCRIPT_DIR" >/tmp/build_image.log 2>&1; then
  build_secs=$(($(date +%s) - t_start))
  ok "image built in ${build_secs}s"
else
  err "docker build failed (see /tmp/build_image.log)"
  tail -20 /tmp/build_image.log | sed 's/^/    /'
  exit 1
fi

# Confirm the tag is present (catches the rare case where build succeeds but the tag isn't set).
if ! docker image inspect "$TAG" >/dev/null 2>&1; then
  err "image $TAG not found after build (this shouldn't happen)"
  exit 1
fi
IMAGE_BYTES=$(docker image inspect --format='{{.Size}}' "$TAG" 2>/dev/null || echo 0)
ok "uncompressed image size: $(human_size "$IMAGE_BYTES")"

# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
section "Export to gzipped tar"
info "archive: $ARCHIVE"

t_start=$(date +%s)
# Use the docker save / gzip pipe with explicit pipefail so a save failure aborts.
set -o pipefail
if docker save "$TAG" | gzip -c > "$ARCHIVE.tmp"; then
  mv "$ARCHIVE.tmp" "$ARCHIVE"
  save_secs=$(($(date +%s) - t_start))
  ok "archive written in ${save_secs}s"
else
  err "docker save | gzip failed"
  rm -f "$ARCHIVE.tmp"
  exit 1
fi

# ---------------------------------------------------------------------------
# Size + checksum
# ---------------------------------------------------------------------------
section "Size + checksum"

BYTES=$(filesize_bytes "$ARCHIVE")
info "size:   $(human_size "$BYTES")"

# Rules: "Maximum 10 GB". Using decimal interpretation (1 GB = 1e9 bytes) since
# that's the more conservative reading; binary 10 GiB ≈ 10.74 GB decimal.
LIMIT_BYTES=10000000000  # 10 GB decimal
WARN_BYTES=9000000000    # 9 GB decimal — warn at 90 %

if [[ "$BYTES" -gt "$LIMIT_BYTES" ]]; then
  err "archive size $(human_size "$BYTES") EXCEEDS the 10 GB rules limit"
  err "rejected — slim the image (remove dev-only packages, multi-stage build) or you cannot submit"
  exit 1
elif [[ "$BYTES" -gt "$WARN_BYTES" ]]; then
  warn "archive size > 9 GB; you have headroom but it's close to the 10 GB cap"
fi
ok "size within rules limit (<= 10 GB)"

SHA=$(sha256_of "$ARCHIVE")
info "sha256: $SHA"

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
section "Done"
printf '  %sReady to submit.%s\n\n' "$GREEN" "$RESET"
printf '  Image tag:   %s\n' "$TAG"
printf '  Archive:     %s\n' "$ARCHIVE"
printf '  Size:        %s\n' "$(human_size "$BYTES")"
printf '  SHA256:      %s\n' "$SHA"
printf '\n'
printf '  Next steps (per SUBMISSION.md § 6):\n'
printf '    1. Run the full Docker smoke if you haven'\''t already:\n'
printf '       ./verify_submission.sh\n'
printf '    2. Upload %s to Google Drive\n' "$(basename "$ARCHIVE")"
printf '       Set sharing to "Anyone with the link can view"\n'
printf '    3. Email submission@dataagent.top from the team leader address:\n'
printf '       Subject: [KDDCup2026 Data Agents] Submission - %s - v%s\n' "$TEAM_ID" "$VERSION"
printf '       Body:    team_id=%s, version=v%s, drive_url=<link>, sha256=%s\n' "$TEAM_ID" "$VERSION" "${SHA:0:16}..."
printf '\n'
exit 0
