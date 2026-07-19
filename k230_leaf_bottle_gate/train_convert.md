# 训练和转换流程

## 1. 数据集目录

按 YOLOv5 分类任务组织数据：

```text
leaf_bottle/
  train/
    leaf/
    bottle/
    background/
  val/
    leaf/
    bottle/
    background/
```

建议先做原型每类至少 200-500 张，正式演示尽量更多。数据要覆盖真实水面场景：不同光照、反光、角度、远近、半浸水、遮挡、空水面、闸门边缘、泡沫和其他干扰物。

## 2. 训练 YOLOv5 分类模型

```bash
git clone https://github.com/ultralytics/yolov5.git
cd yolov5
pip install -r requirements.txt

python classify/train.py \
  --model yolov5n-cls.pt \
  --data /path/to/leaf_bottle \
  --epochs 100 \
  --batch-size 8 \
  --imgsz 224 \
  --device 0
```

没有 GPU 时把 `--device 0` 改成 `--device cpu`，训练会慢很多。

## 3. 导出 ONNX

```bash
python export.py \
  --weights runs/train-cls/exp/weights/best.pt \
  --imgsz 224 \
  --batch 1 \
  --include onnx
```

如果训练输出目录不是 `exp`，把路径改成实际的 `runs/train-cls/exp*/weights/best.pt`。

## 4. 转成 K230 kmodel

官方示例使用 nncase/nncase-kpu 转换。版本要和你的 CanMV 固件对应；不一致时容易出现模型加载失败。

```bash
sudo apt-get install -y dotnet-sdk-7.0
pip install --upgrade pip
pip install nncase==2.11.0 nncase-kpu==2.11.0
pip install onnx==1.15.0 onnxruntime==1.19.0 onnxsim==0.4.36

wget https://kendryte-download.canaan-creative.com/developer/k230/yolo_files/test_yolov5.zip
unzip test_yolov5.zip

cd test_yolov5/classify
python to_kmodel.py \
  --target k230 \
  --model ../../runs/train-cls/exp/weights/best.onnx \
  --dataset ../test \
  --input_width 224 \
  --input_height 224 \
  --ptq_option 0
```

把生成的 `best.kmodel` 重命名为 `leaf_bottle_cls.kmodel`，复制到 K230 的 `/data/leaf_bottle_cls.kmodel`。
