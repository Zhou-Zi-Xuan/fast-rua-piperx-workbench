#!/usr/bin/env bash
set -eo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
case "${1-}" in
  observe|live)
    source "$project_dir/../../scripts/ros_env.sh"
    ;;
esac
exec /usr/bin/python3 -B "$project_dir/bridge.py" "$@"
