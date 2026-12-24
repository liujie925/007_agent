#!/usr/bin/env bash
# Run the agent from the project root.
#   bash scripts/run_agent.sh [agent arguments...]
# Extra arguments are forwarded to `python3 -m agent run` (e.g. --max-llm-calls 20).
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
exec python3 -m agent run "$@"
