#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

log() { echo "$@" >&2; }

log "Starting api-docs-mcp server..."
exec uv run api-docs-mcp serve
