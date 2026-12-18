#!/usr/bin/env bash
# Wrapper: this checkout is behind main / lacks --hide-weak-gradient.
# Run the worktree that already has crop-retry + artwork-full + the flag.
set -euo pipefail
wt="$HOME/.t3/worktrees/realtime-card-detection/comvision-low-confidenc-8855a2986391f3b1"
if [[ ! -x "$wt/silentrun.sh" ]]; then
  printf 'Missing %s/silentrun.sh\n' "$wt" >&2
  exit 1
fi
exec "$wt/silentrun.sh" "$@"
