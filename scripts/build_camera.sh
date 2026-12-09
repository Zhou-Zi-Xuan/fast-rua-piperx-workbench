#!/usr/bin/env bash
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$here/ros_env.sh"
src="$workbench_root/workbench/real"
cmake -S "$src" -B "$workbench_root/build/rgbd_stream" -DCMAKE_BUILD_TYPE=Release
cmake --build "$workbench_root/build/rgbd_stream" --target rgbd_stream
cmake --install "$workbench_root/build/rgbd_stream" --prefix "$src"
