# 随包权重

[inbox/best.pt](inbox/best.pt) 是小黑船 YOLO11n 单类检测权重，类别为 0 vessel。

## 训练记录

- MANTA 批次：zws20261224-193856
- 训练：两台服务器共 4 张 RTX 4090，100 轮，早停关闭
- 选用权重：第 6 轮
- 主开发集：AP50 96.56%，AP50:95 72.65%
- 跨日期开发集：AP50 100%，AP50:95 68.27%
- 训练、调参和选模均未使用 63 张留出图
- 训练输入尺寸：1280×1280
- Jetson 管线仍按仓库 pipeline.py 的 IMAGE_SIZE=640 生成 TensorRT 引擎，上传后应在目标设备上重新构建并验证引擎

## SHA-256

69d9cc9d54db1914b7f806ce28a5b7721a61fbd3d550678dc9b7bfee1fdce9f5

完整的已验证 PT/ONNX 检测包见本次 GitHub 发布附件。
