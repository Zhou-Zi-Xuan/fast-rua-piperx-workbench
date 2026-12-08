#!/usr/bin/env bash
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$here/ros_env.sh"
src="$workbench_root/projects/fast_rua_piperx/real"
cmake -S "$src" -B "$workbench_root/build/camera" -DCMAKE_BUILD_TYPE=Release
cmake --build "$workbench_root/build/camera" --target rgbd_stream
cmake --install "$workbench_root/build/camera" --prefix "$src"
