# K230 树叶/白色小瓶自分类与闸门控制

本方案使用 01Studio CanMV K230 镜像自带的 `recognition.kmodel` 提取特征，在板端登记树叶、白色小瓶和空画面后进行余弦相似度分类。不需要准备数据集，不需要训练新模型。

## 目录文件

- `main.py`：推荐主程序，包含特征登记、持久化、分类防抖和舵机闸门控制。
- `servo_test.py`：独立校准舵机开闭位置。
- `models/recognition.kmodel`：从 01Studio `2026-1-20 / V1.4-41 / nncase 2.9.0` 官方 SD 镜像提取的备份。
- `main_yolo_custom.py`：保留的原自定义 YOLO 分类方案，需要训练好的 `leaf_bottle_cls.kmodel`，本次不使用。

## 1. SD 卡和模型

普通 CanMV K230 需要从 MicroSD 卡启动。请使用与 01Studio 教程配套的 SD 卡版镜像，不要混用 EMMC 镜像或其他 nncase 版本的模型。

正常的 01Studio 镜像已经包含：

```text
/sdcard/examples/kmodel/recognition.kmodel
```

因此首选直接使用镜像内的文件。只有当该路径缺少模型，且板卡确认使用同一版 `V1.4-41 / nncase 2.9.0` 镜像时，才将本工程的备份复制到上述路径。

## 2. 先校准舵机

接线：

- 舵机信号线接 `GPIO42 / PWM0`。
- 水闸舵机建议使用独立 `5V` 电源。
- 舵机电源 `GND` 与 K230 `GND` 必须共地。

用 CanMV IDE 运行 `servo_test.py`，观察舵机是否在开闸和关闸位置之间循环。若机械结构顶死，立即断电并缩小范围：

```python
GATE_CLOSED_US = 900
GATE_OPEN_US = 2100
```

校准后把同样的数值写入 `main.py`。

## 3. 第一次特征登记

1. 用 CanMV IDE 打开并运行 `main.py`。
2. 程序会先把闸门保持在关闭位置。
3. LCD 显示 `LEARN leaf 1/3` 时，将树叶放入黄色中心框并按一次 `KEY`。改变小幅角度后共采集 3 次。
4. LCD 显示 `LEARN bottle 1/3` 时，在深色哑光背景上放入白色小瓶，正面、侧面、略倾斜各采集一次。
5. LCD 显示 `LEARN empty 1/2` 时，保持识别区内无物体，采集 2 次真实空背景。
6. 显示识别结果后，特征会保存到 `/sdcard/leaf_bottle_features/`，下次开机直接加载。

需要重新登记时，开机启动程序时按住 `KEY` 约 1.5 秒；或者临时将：

```python
FORCE_RELEARN = True
```

重新登记一次后再改回 `False`。

## 4. 识别和闸门逻辑

- `bottle` 连续 3 帧通过阈值：开闸。
- `leaf` / `empty` / `unknown` 连续 5 帧：关闸。
- 开闸后至少保持 1.2 秒，避免小瓶通过时提前关门。
- 相似度低于 `0.60`，或第一名和第二名差距小于 `0.05`，按 `unknown` 处理。

首次板端测试要记录 LCD/串口中的 `score` 和 `gap`。如果白瓶经常成为 `unknown`，可将 `MATCH_THRESHOLD` 从 `0.60` 小幅降低；如果空画面会误判为白瓶，则提高阈值或重新采集 `empty`。

## 5. 离线上电运行

识别和舵机分别验证通过后，将本工程的 `main.py` 复制到板卡 `/sdcard/main.py`。重启后 CanMV 会自动运行。

## 版本和来源

- 01Studio 官方资源包：`01Studio_K230_Resources_2026-1-20.rar`
- 资源包 SHA-256：`fb3aa0d1d3975053974dd2d5481569316025a243c5f1ecb5b8266e20204636a7`
- `recognition.kmodel` 大小：`5,716,256 bytes`
- `recognition.kmodel` SHA-256：`2a73658f69b204bdbf8fa08cc94b860ad7995332adf475bfcae2d50b82429ca4`
- 官方自分类教程：<https://wiki.01studio.cc/docs/canmv_k230/machine_vision/ai_vision/self_learning/>
- 官方舵机教程：<https://wiki.01studio.cc/docs/canmv_k230/sensor_module/servo/>
