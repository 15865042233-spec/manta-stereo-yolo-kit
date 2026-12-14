# 随包权重

[inbox/best.pt](inbox/best.pt) 是小黑船 YOLO11n 单类检测权重，类别为 `0 vessel`，输入尺寸为 640×640。权重来自 50 对双目图像人工复核后的补训，选用验收报告指定的第 1 轮权重。

SHA-256

```text
5fe40a3cc11317114b5f66d6ab65a0a83932e441cae209375903bb8517430952
```

Jetson 首次运行时会由该权重在目标设备上生成 TensorRT 引擎。配置和自动训练方法见 [使用说明](README.md)。
