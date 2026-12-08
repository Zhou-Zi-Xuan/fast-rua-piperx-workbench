# Fast-RUA / PiperX 单臂工作台

在浏览器中查看固定相机和腕部相机，给 PiperX 下达自然语言任务，逐轮检查 Fast-RUA 的视觉输入、工具调用和实际动作反馈。网页、相机采集与单臂控制运行在机器人工作站，模型推理通过 SSH 交给 H200。

## 在现有 PiperX 工作站启动

在克隆或解压后的仓库根目录打开终端。首次运行先编译 RGB-D 采集程序。下面使用当前工作站已有的 ROS 驱动环境。

```bash
export PIPERX_ROS_SETUP=/home/xuan/robotics/piperx/common/ros2_ws/install/setup.bash
bash scripts/build_camera.sh
bash web.sh
```

浏览器打开 <http://127.0.0.1:8780>。以后在配置好同一环境变量的终端运行 `bash web.sh` 即可。结束当前任务用页面的「停止本次运行」。关闭整个工作台在启动终端按 **Ctrl+C**。同一台机械臂一次只使用一个部署副本。

## 从预检到人工评价

1. 等待首页显示双视角和关节反馈，检查 H200 状态。
2. 输入任务，例如「把蓝色物块放进绿色盒子里」，点击「规划预检」。打开「模型输入」检查该轮原图、选点和首段路径结果。
3. 确认现场条件后点击「实机执行」。执行会重新观察和推理。查看每轮的工具返回、已完成动作数和停止原因。
4. 在「实验记录」打开对应会话，根据现场是否完成放置保存「成功」或「失败」及备注。历史图片和评价保存在该部署自己的运行目录。

## 仓库内容

| 路径 | 用途 |
| --- | --- |
| `projects/fast_rua_piperx/web/` | 中文网页、运行管理、历史回放与原始数据查看 |
| `projects/fast_rua_piperx/real/` | 单臂工具、任务循环、相机、抓取测量、轨迹检查与回零 |
| `projects/fast_rua_piperx/model_service/` | 模型连接与工具调用格式 |
| `projects/fast_rua_piperx/observation/` | 只读观测、图像预热与报告检查 |
| `common/`、`projects/blue_block_pick/`、`projects/pear_piperx/` | 驱动接口、相机枚举、机械臂几何、桌面检查、只读关节反馈 |
| `data/calibration/global/20261204_175220/` | 当前固定相机的内参、相机外参和桌面参考 |
| `projects/fast_rua_piperx/runs/` | 每次运行在本机生成的图片、模型记录和评价，Git 默认忽略 |

新工作站的依赖、H200 连接、回零、故障定位与离线验证见[安装与操作手册](docs/使用说明.md)。上游版本与许可见[第三方来源](docs/第三方来源.md)。
