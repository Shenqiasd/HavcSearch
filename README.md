# 冷却塔批量扫描工具 (Cooling Tower Batch Scanner)

基于深度学习的楼顶冷却塔自动检测工具，用于从航拍/卫星图片中批量识别冷却塔设备，验证企业是否使用中央空调水冷机组。

## 版本说明

| 版本 | 文件 | 模型 | 说明 |
|------|------|------|------|
| **V2（推荐）** | `batch_scan_v2.py` | YOLO-World + TowerScout EfficientNet-B5 | 双模型流水线，先检测后分类确认，准确率更高 |
| V1 | `batch_scan.py` | YOLO-World | 单模型零样本检测，速度快但准确率较低 |

## 双模型流水线原理（V2）

```
航拍图片 → YOLO-World零样本检测 → 裁剪候选区域 → EfficientNet-B5分类确认 → 最终判定
                  ↓                                      ↓
          找出疑似冷却塔区域                    对每个区域二分类（是/否冷却塔）
```

1. **YOLO-World**：对整张图片进行零样本目标检测，找出所有疑似冷却塔的候选区域
2. **TowerScout EfficientNet-B5**：对每个裁剪出的候选区域进行二分类确认（冷却塔/非冷却塔）
3. **综合判定**：结合两个模型的结果，给出最终判定和置信度

## 环境安装

```bash
# 核心依赖
sudo pip3 install ultralytics torch torchvision efficientnet_pytorch

# CLIP依赖（YOLO-World需要）
sudo pip3 install git+https://github.com/ultralytics/CLIP.git ftfy
```

## 权重文件

| 模型 | 文件 | 位置 | 获取方式 |
|------|------|------|---------|
| YOLO-World | yolov8s-worldv2.pt | `weights/` | 首次运行自动下载 |
| EfficientNet-B5 | b5_unweighted_best.pt | `weights/` | [Google Drive](https://drive.google.com/file/d/1Cs3nXQddNf-Y0HYO8a5Yvm6mNB-Rx8HP/view) |

## 使用方法

### 双模型流水线扫描（V2，推荐）

```bash
# 基础用法
python3 batch_scan_v2.py --input_dir ./企业图片 --output_dir ./扫描结果

# 高精度扫描 + 保存标注图 + 关联企业信息
python3 batch_scan_v2.py \
    --input_dir ./企业图片 \
    --output_dir ./扫描结果 \
    --save_annotated \
    --mapping enterprise_mapping.csv

# 调整阈值（更严格）
python3 batch_scan_v2.py \
    --input_dir ./企业图片 \
    --output_dir ./扫描结果 \
    --yolo_conf 0.10 \
    --en_threshold 0.6
```

### 单模型模式

```bash
# 仅YOLO-World（无EfficientNet权重时）
python3 batch_scan_v2.py --input_dir ./images --output_dir ./results --yolo_only

# 仅EfficientNet（适合已裁剪的冷却塔小图）
python3 batch_scan_v2.py --input_dir ./images --output_dir ./results --en_only
```

### V1 单模型扫描

```bash
python3 batch_scan.py --input_dir ./images --output_dir ./results
```

## V2 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input_dir` | 必填 | 输入图片文件夹路径 |
| `--output_dir` | 必填 | 输出结果文件夹路径 |
| `--yolo_conf` | 0.05 | YOLO检测置信度阈值（越低越敏感） |
| `--en_threshold` | 0.5 | EfficientNet分类阈值（越高越严格） |
| `--en_weights` | weights/b5_unweighted_best.pt | EfficientNet权重路径 |
| `--yolo_model_size` | s | YOLO模型大小: s/m/l/x |
| `--save_annotated` | 否 | 保存带检测框的标注图片 |
| `--mapping` | 无 | 图片-企业映射CSV文件 |
| `--device` | 自动 | 运行设备: cpu/cuda |
| `--yolo_only` | 否 | 仅使用YOLO-World |
| `--en_only` | 否 | 仅使用EfficientNet |

## 映射CSV格式

用于将图片文件名与企业信息关联：

```csv
filename,户号,户名,用电地址,行业分类
img001.jpg,3105000863976,上海XX公司,上海市浦东新区XX路,制造业
img002.jpg,3105000864123,上海YY酒店,上海市浦东新区YY路,住宿和餐饮业
```

## 输出文件

| 文件 | 说明 |
|------|------|
| `scan_results_YYYYMMDD_HHMMSS.csv` | 所有图片的扫描结果汇总 |
| `scan_results_YYYYMMDD_HHMMSS.json` | 详细结果（含检测框坐标、每个区域的概率） |
| `detected_enterprises_YYYYMMDD_HHMMSS.csv` | 仅包含检测到冷却塔的企业（按置信度排序） |
| `annotated/` | 带检测框标注的图片（需启用 `--save_annotated`） |

### 标注图片颜色说明

| 颜色 | 含义 |
|------|------|
| 绿色框 | EfficientNet确认的冷却塔区域（概率 >= 阈值） |
| 黄色框 | YOLO检测到但EfficientNet未确认的区域 |
| 青色框 | 仅YOLO模式下的检测框 |

## 判定逻辑（V2 双模型）

| 判定结果 | 条件 | 可信度 |
|----------|------|--------|
| **双模型确认** | YOLO检测到 + EfficientNet概率 >= 阈值 | 高 |
| **疑似冷却塔** | YOLO核心类别 >= 0.15 且 EN概率 >= 阈值x0.6 | 中 |
| **YOLO单独检测** | 仅YOLO检测到，EN未确认 | 低 |
| **未检测到** | 两个模型均未检测到 | - |

## 性能参考

| 设备 | V2速度 | 2549张预计耗时 |
|------|--------|---------------|
| CPU (4核) | ~0.1张/秒 | ~7小时 |
| GPU (RTX 3060) | ~10张/秒 | ~4分钟 |
| GPU (A100) | ~30张/秒 | ~1.5分钟 |

## 图片获取建议

企业楼顶航拍/卫星图片可从以下来源获取：

1. **百度地图卫星视图** — 免费，覆盖全国
2. **高德地图卫星视图** — 免费，覆盖全国
3. **Google Earth** — 高分辨率，部分地区需VPN
4. **天地图** — 政府官方，高精度
5. **无人机航拍** — 最高精度，需实地拍摄

建议图片分辨率不低于 800x800 像素，俯视角度拍摄效果最佳。

## 目录结构

```
cooling_tower_detector/
├── batch_scan_v2.py          # V2 双模型流水线（推荐）
├── batch_scan.py             # V1 YOLO-World单模型
├── README.md                 # 本文档
├── weights/
│   ├── b5_unweighted_best.pt # TowerScout EfficientNet-B5 权重
│   └── yolov8s-worldv2.pt    # YOLO-World 权重（自动下载）
├── test_images/              # 测试图片
└── test_output_v2/           # 测试输出
    ├── scan_results_*.csv
    ├── scan_results_*.json
    ├── detected_enterprises_*.csv
    └── annotated/            # 标注图片
```

## 注意事项

1. 双模型流水线比单模型更准确，但速度较慢（CPU上约慢10倍），建议优先使用GPU。
2. 图片质量对检测效果影响很大，模糊、遮挡、角度偏差都会降低准确率。
3. 首次运行时YOLO-World模型会自动下载（约25MB），之后会缓存在本地。
4. EfficientNet权重需手动下载并放置到 `weights/` 目录。
5. 建议将结果作为**初筛参考**，高置信度（双模型确认）可直接采信，疑似结果建议人工复核。

## 技术参考

- [TowerScout](https://github.com/TowerScout/TowerScout) — UC Berkeley 冷却塔检测项目
- [Ultralytics YOLO-World](https://docs.ultralytics.com/models/yolo-world/) — 零样本目标检测
- [EfficientNet](https://github.com/lukemelas/EfficientNet-PyTorch) — 高效图像分类模型
