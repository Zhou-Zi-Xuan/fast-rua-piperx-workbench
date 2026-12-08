# Source from a Bash entry point before starting system Python or CMake.
workbench_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ros_setup=${PIPERX_ROS_SETUP:-"$workbench_root/common/ros2_ws/install/setup.bash"}
if [[ -r "$ros_setup" ]]; then
    source "$ros_setup"
elif [[ -z "${PIPERX_ROS_SETUP:-}" ]] && [[ -n "${AMENT_PREFIX_PATH:-}" ]]; then
    : # Use the ROS environment already sourced by the operator.
else
    echo '请将 PIPERX_ROS_SETUP 指向已编译的 PiperX ROS 工作区的 install/setup.bash。' >&2
    return 1
fi
