# Fast-RUA 工作台 · PiperX 六轴单臂真机适配

这套工作台用 Fast-RUA 控制一台 **AgileX PiperX 六轴单臂**，搭配一只 **80 mm 行程的 AGX 平行夹爪**、一台固定 RGB-D 相机和一台腕部 RGB 相机。你可以输入「把蓝色物块放进绿色盒子里」，先看模型选了哪个点、第一段路径能否通过预检，再决定是否让真机执行。

H200 接收图像、任务和关节状态并返回工具调用。机器人工作站负责将选点转换到机械臂基座坐标系，检查路径与桌面净空，分别下发单臂移动和夹爪开合指令。仓库附带的标定对应这台设备的相机、底座和桌面安装位置。

## 工作台界面

![PiperX 单臂工作台的预检界面，左侧为固定相机和腕部相机示意图，右侧为示例工具调用](docs/images/workbench.png)

截图来自当前工作台页面，使用离线示例数据。左侧展示固定相机和腕部相机的示意画面，右侧展示模型请求、工具调用和预检状态。

## 在现有工作站启动

在仓库根目录运行以下命令。首次使用或升级目录结构后，先编译相机采集程序。

```bash
export PIPERX_ROS_SETUP=/home/xuan/robotics/piperx/common/ros2_ws/install/setup.bash
bash scripts/build_camera.sh
bash web.sh
```

打开 <http://127.0.0.1:8780>。日常启动只需在配置好 ROS 环境的终端运行 `bash web.sh`。要停止任务，点击「停止本次运行」。要关闭工作台，在启动终端按 **Ctrl+C**。

## 文件夹里有什么

| 目录 | 内容 |
| --- | --- |
| [workbench/](workbench/) | 工作台应用。`web/` 是网页与历史回放，`model_service/` 连接 H200，`observation/` 提供只读观测。 |
| [workbench/real/](workbench/real/) | Fast-RUA 的单臂执行逻辑。模型可调用的工具、抓取与放置流程、运动预检和回零都在这里。 |
| [piperx/](piperx/) | 真机硬件适配。`ros/` 对接驱动，`cameras/` 识别相机，`feedback/` 读取状态，`geometry/` 计算运动学，`description/` 和 `calibration/` 保存 URDF 与实测标定。 |
| [workbench/runs/](workbench/runs/) | 本机生成的每次实验记录，包括图像、工具日志和人工评价。Git 默认忽略运行数据。 |
| [scripts/](scripts/) | ROS 环境加载与 RGB-D 相机程序编译脚本。 |
| [docs/](docs/) · [licenses/](licenses/) | 安装与操作手册、界面截图、第三方来源及许可。 |

## 第一次运行任务

1. 在「规划预检」中检查模型看到的固定视角和腕部视角，核对选点与首段路径。
2. 确认现场可执行后点击「实机执行」。工作台会重新采图推理，并逐轮显示工具反馈和实际动作数。
3. 打开「实验记录」，根据物块是否放进盒子保存人工评价。

完整的环境配置、旧实验迁移、命令行用法和故障定位见[安装与操作手册](docs/使用说明.md)。模型与驱动来源见[第三方来源](docs/第三方来源.md)。
