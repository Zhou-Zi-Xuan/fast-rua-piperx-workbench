#!/usr/bin/env bash
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$here/../../scripts/ros_env.sh"
exec /usr/bin/python3 -B "$here/web/server.py" "$@"
