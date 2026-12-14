# Manta 纯双目 YOLO 工具

本仓库附带已训练的 [小黑船权重](inbox/best.pt) 和 [版本说明](MODEL.md)。

放入已训练的小黑船 YOLO 权重后，可以在 Jetson 上生成推理引擎、回放双目录像或连接双目相机。后续可以用新录像自动预标注，从当前上线权重微调，并用独立标注画面比较两个 TensorRT 引擎。

## 首次使用

1. 将整个目录放到 Jetson。使用 Python 3.10 或更新版本，以及与 JetPack 匹配的 CUDA PyTorch 和 TensorRT Python 环境。安装与现有权重兼容的 Ultralytics、OpenCV 和 NumPy。引擎在目标 Jetson 上生成。
2. 在上述 Python 环境内执行一次服务安装。它沿用 Manta 的双目录像目录，并随 Jetson 开机启动。实际录像位置不同可用 `--recordings` 指定。
3. 将可信的小黑船单类检测权重放到 `inbox/best.pt`。类别 0 可命名为 `vessel`、`black_model_speedboat` 或 `black_speedboat`，引擎统一输出 `vessel`。服务会自动构建并预热初始引擎。

```bash
python3 install_auto.py
journalctl -u manta-stereo-yolo.service -f
```

要查看一段 2560×720 左右并排的双目录像，可以运行独立预览。预览约每秒检查一次模型版本，候选上线后自动加载。

```bash
python3 pipeline.py preview --video /path/to/stereo_clip.mp4 --frames 100 --show
```

无图形桌面时去掉 `--show`，程序逐帧在终端输出位置、置信度和距离。连接真实双目时，用 `--camera /dev/v4l/by-path/实际设备路径` 替换 `--video`，并确认设备已释放。

- 默认左目转正 180°，相机正装用 `--rotate 0`。录制、训练和验收要用同样的方向及图像预处理。
- 把该相机的实测鱼眼标定文件命名为 `calibration.npz` 放在工具根目录，或传入 `--calibration`。沿用 Manta `StereoProbe`，校准文件需包含 `kl,dl,kr,dr,r,t`，其中 `t` 的单位为毫米。未提供标定时可以检测船框，距离字段为 `null`。同一帧的视差支持不足时，距离也为 `null`。
- 本工具有独立的检测入口和版本记录。用 `python3 pipeline.py status` 可查看当前引擎的绝对路径，供 Manta 的现有模型加载入口使用。

## 录像结束后自动训练

首次准备一份人工确认的验收图像及 YOLO 标注，默认位置为 `data/acceptance/images` 和 `data/acceptance/labels`。每个图片要有同名 `.txt`，确认无船的图片用空标注文件。整段留出不同时间的画面，包含有船、无船和易误检片段，验收数据可反复复用。

服务每 5 秒查看一次录像目录。它等待录像正常写完，且目录里的新录像连续 30 秒没有变化，然后逐段处理。首次启动会记录并略过当时已有的片段。之后每个已处理片段的内容标识保存于 `watch-state.json`，重启时继续处理待办片段。临时故障从 60 秒后开始自动重试，重试间隔上限为 10 分钟。

每秒抽取约一张左目图像。当前模型给高置信度目标预标框，样本追加到 `data/train`。可以把已有人工标注的同一单类 YOLO 数据一起放在这里，也可补标模型漏掉的目标。训练默认 640 像素、batch 1、5 epoch。想先测 8 GB Jetson 的用时，可以首次安装服务时加 `--epochs 1`，后续再按实测调整。正装的相机安装服务时同时设 `--rotate 0`。

程序用当前版本的 `.pt` 微调，构建候选 TensorRT 引擎。两个实际引擎在同一批验收帧上使用相同的 0.60 置信度和 0.50 匹配 IoU。漏检、误检中至少一项减少且另一项不增加时才切换版本。平局、退化或构建失败时继续使用当前版本。切换后的权重同时成为下一轮微调起点。

如果候选由其他机器训练，在已有上线版本时可把它放到 `inbox/best.pt`，再运行：

```bash
python3 pipeline.py candidate
```

验收录像和训练录像要分开选段。程序会拒绝内容完全相同的文件，划分时还需避开同一段录像的相邻帧。首次实机验证可用 `tegrastats` 观察 RAM 峰值。工作区套件测试命令为 `python3 -B -m unittest discover -v`。
