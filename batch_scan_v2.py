#!/usr/bin/env python3
"""
冷却塔批量扫描工具 V2 (Cooling Tower Batch Scanner V2)
=====================================================

双模型流水线：YOLO-World（候选区域检测）+ TowerScout EfficientNet-B5（分类确认）

流水线逻辑:
    1. YOLO-World 对整张图片进行零样本检测，找出疑似冷却塔的候选区域
    2. 裁剪出每个候选区域
    3. EfficientNet-B5（TowerScout预训练权重）对裁剪区域进行二分类确认
    4. 综合两个模型的结果给出最终判定

使用方法:
    python3 batch_scan_v2.py --input_dir <图片文件夹> --output_dir <输出文件夹> [选项]

示例:
    # 基础用法
    python3 batch_scan_v2.py --input_dir ./images --output_dir ./results

    # 高精度扫描 + 保存标注图 + 关联企业信息
    python3 batch_scan_v2.py --input_dir ./images --output_dir ./results \\
        --save_annotated --mapping mapping.csv

    # 仅使用 YOLO-World（不使用 EfficientNet 二次确认）
    python3 batch_scan_v2.py --input_dir ./images --output_dir ./results --yolo_only

    # 仅使用 EfficientNet（对整张图直接分类，适合已裁剪的小图）
    python3 batch_scan_v2.py --input_dir ./images --output_dir ./results --en_only

依赖安装:
    sudo pip3 install ultralytics torch torchvision efficientnet_pytorch
    sudo pip3 install git+https://github.com/ultralytics/CLIP.git ftfy

权重文件:
    - YOLO-World: 自动下载 (yolov8s-worldv2.pt)
    - EfficientNet-B5: 需手动放置到 weights/b5_unweighted_best.pt
      下载地址: https://drive.google.com/file/d/1Cs3nXQddNf-Y0HYO8a5Yvm6mNB-Rx8HP/view

作者: Manus AI
日期: 2026-03-24
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


# ============================================================
# EfficientNet 分类模型（TowerScout）
# ============================================================

class TowerScoutClassifier:
    """TowerScout EfficientNet-B5 冷却塔分类器"""
    
    def __init__(self, weights_path, device='cpu'):
        from efficientnet_pytorch import EfficientNet
        
        print(f"[INFO] 加载 TowerScout EfficientNet-B5 分类器...")
        self.device = device
        
        # 构建模型（与TowerScout原始代码一致）
        self.model = EfficientNet.from_pretrained('efficientnet-b5', include_top=True)
        self.model._fc = nn.Sequential(
            nn.Linear(2048, 512),
            nn.Linear(512, 1)
        )
        
        # 加载TowerScout预训练权重
        state_dict = torch.load(weights_path, map_location=device)
        self.model.load_state_dict(state_dict)
        self.model.to(device)
        self.model.eval()
        
        # 预处理（与TowerScout原始代码一致：Resize 456x456 + ImageNet归一化）
        self.transform = transforms.Compose([
            transforms.Resize((456, 456)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        print(f"[INFO] EfficientNet-B5 加载完成 (设备: {device})")
    
    def classify(self, pil_image):
        """
        对单张PIL图片进行冷却塔分类。
        
        参数:
            pil_image: PIL Image对象（RGB）
        
        返回:
            float: 冷却塔概率 (0-1)
        """
        inp = self.transform(pil_image.convert('RGB')).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(inp)
            prob = torch.sigmoid(output).item()
        return prob
    
    def classify_batch(self, pil_images):
        """
        对多张PIL图片进行批量分类。
        
        参数:
            pil_images: PIL Image对象列表
        
        返回:
            list[float]: 冷却塔概率列表
        """
        if not pil_images:
            return []
        
        tensors = [self.transform(img.convert('RGB')) for img in pil_images]
        batch = torch.stack(tensors).to(self.device)
        with torch.no_grad():
            outputs = self.model(batch)
            probs = torch.sigmoid(outputs).squeeze(-1).tolist()
        
        if isinstance(probs, float):
            probs = [probs]
        return probs


# ============================================================
# YOLO-World 检测模型
# ============================================================

class YOLOWorldDetector:
    """YOLO-World 零样本冷却塔检测器"""
    
    def __init__(self, model_size='s', device=None):
        from ultralytics import YOLO
        
        model_name = f'yolov8{model_size}-worldv2.pt'
        print(f"[INFO] 加载 YOLO-World 检测器: {model_name}")
        self.model = YOLO(model_name)
        
        # 设置冷却塔相关检测类别
        self.target_classes = [
            'cooling tower',
            'rooftop cooling tower',
            'water cooling tower',
            'HVAC equipment',
            'air conditioning unit',
            'cooling fan',
        ]
        self.model.set_classes(self.target_classes)
        
        # 核心类别（直接指示冷却塔）
        self.core_classes = {'cooling tower', 'rooftop cooling tower', 'water cooling tower'}
        
        if device:
            self.model.to(device)
        
        print(f"[INFO] YOLO-World 加载完成, 检测类别: {self.target_classes}")
    
    def detect(self, image_path, conf_threshold=0.05):
        """
        对单张图片进行冷却塔候选区域检测。
        
        参数:
            image_path: 图片路径
            conf_threshold: 置信度阈值
        
        返回:
            list[dict]: 检测结果列表，每个包含 class, confidence, bbox
        """
        results = self.model(image_path, conf=conf_threshold, verbose=False)
        result = results[0]
        
        detections = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = result.names[cls_id]
            bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
            
            detections.append({
                'class': cls_name,
                'confidence': round(conf, 4),
                'bbox': [round(x, 1) for x in bbox],
                'is_core': cls_name in self.core_classes,
            })
        
        return detections


# ============================================================
# 双模型流水线
# ============================================================

class DualModelPipeline:
    """YOLO-World + EfficientNet 双模型冷却塔检测流水线"""
    
    def __init__(self, yolo_model_size='s', en_weights_path=None, device='cpu',
                 yolo_only=False, en_only=False):
        self.yolo_only = yolo_only
        self.en_only = en_only
        self.device = device
        
        # 加载 YOLO-World
        if not en_only:
            self.detector = YOLOWorldDetector(model_size=yolo_model_size, device=device)
        else:
            self.detector = None
        
        # 加载 EfficientNet
        if not yolo_only and en_weights_path and os.path.exists(en_weights_path):
            self.classifier = TowerScoutClassifier(weights_path=en_weights_path, device=device)
        else:
            self.classifier = None
            if not yolo_only:
                print("[警告] EfficientNet权重未找到，将仅使用YOLO-World检测")
    
    def scan_image(self, image_path, yolo_conf=0.05, en_threshold=0.5,
                   crop_padding=20):
        """
        对单张图片执行双模型流水线扫描。
        
        流程:
            1. YOLO-World 检测候选区域
            2. 裁剪候选区域（带padding）
            3. EfficientNet 对每个裁剪区域分类确认
            4. 综合判定
        
        参数:
            image_path: 图片路径
            yolo_conf: YOLO检测置信度阈值
            en_threshold: EfficientNet分类阈值
            crop_padding: 裁剪时的边距像素
        
        返回:
            dict: 扫描结果
        """
        result = {
            'image_path': image_path,
            'image_name': os.path.basename(image_path),
            'has_cooling_tower': False,
            'judgment': '未检测到冷却塔',
            'overall_confidence': 0,
            'yolo_detections': [],
            'en_classifications': [],
            'confirmed_regions': [],
        }
        
        # === 模式1: 仅 EfficientNet（适合已裁剪的小图）===
        if self.en_only and self.classifier:
            img = Image.open(image_path).convert('RGB')
            prob = self.classifier.classify(img)
            result['en_classifications'] = [{'region': 'full_image', 'probability': round(prob, 4)}]
            result['overall_confidence'] = round(prob, 4)
            if prob >= en_threshold:
                result['has_cooling_tower'] = True
                result['judgment'] = f'EfficientNet确认冷却塔 (概率: {prob:.3f})'
            else:
                result['judgment'] = f'EfficientNet未确认冷却塔 (概率: {prob:.3f})'
            return result
        
        # === 步骤1: YOLO-World 检测 ===
        detections = self.detector.detect(image_path, conf_threshold=yolo_conf)
        result['yolo_detections'] = detections
        
        if not detections:
            result['judgment'] = 'YOLO-World未检测到任何候选区域'
            return result
        
        # === 模式2: 仅 YOLO-World ===
        if self.yolo_only or self.classifier is None:
            return self._yolo_only_judgment(result, detections)
        
        # === 步骤2: 裁剪候选区域 + EfficientNet 分类 ===
        img = Image.open(image_path).convert('RGB')
        w, h = img.size
        
        crops = []
        crop_infos = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            # 添加padding
            x1 = max(0, x1 - crop_padding)
            y1 = max(0, y1 - crop_padding)
            x2 = min(w, x2 + crop_padding)
            y2 = min(h, y2 + crop_padding)
            
            # 确保裁剪区域有效
            if (x2 - x1) < 10 or (y2 - y1) < 10:
                continue
            
            crop = img.crop((x1, y1, x2, y2))
            crops.append(crop)
            crop_infos.append({
                'bbox': [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                'yolo_class': det['class'],
                'yolo_conf': det['confidence'],
                'is_core': det['is_core'],
            })
        
        if not crops:
            return self._yolo_only_judgment(result, detections)
        
        # 批量分类
        en_probs = self.classifier.classify_batch(crops)
        
        # === 步骤3: 综合判定 ===
        classifications = []
        confirmed = []
        
        for info, prob in zip(crop_infos, en_probs):
            cls_result = {
                'bbox': info['bbox'],
                'yolo_class': info['yolo_class'],
                'yolo_confidence': info['yolo_conf'],
                'en_probability': round(prob, 4),
                'confirmed': prob >= en_threshold,
            }
            classifications.append(cls_result)
            
            if prob >= en_threshold:
                confirmed.append(cls_result)
        
        result['en_classifications'] = classifications
        result['confirmed_regions'] = confirmed
        
        # 最终判定
        if confirmed:
            max_prob = max(c['en_probability'] for c in confirmed)
            result['has_cooling_tower'] = True
            result['overall_confidence'] = round(max_prob, 4)
            result['judgment'] = (
                f'双模型确认冷却塔: {len(confirmed)}个区域通过EfficientNet验证 '
                f'(最高概率: {max_prob:.3f})'
            )
        else:
            # EfficientNet 没有确认任何区域，但YOLO有检测
            max_yolo = max(d['confidence'] for d in detections if d.get('is_core', False)) if any(d.get('is_core') for d in detections) else 0
            max_en = max(en_probs) if en_probs else 0
            
            # 如果YOLO核心类别置信度高但EN概率接近阈值，标记为疑似
            if max_yolo >= 0.15 and max_en >= en_threshold * 0.6:
                result['has_cooling_tower'] = True
                result['overall_confidence'] = round(max_en, 4)
                result['judgment'] = (
                    f'疑似冷却塔: YOLO检测到但EfficientNet概率偏低 '
                    f'(YOLO: {max_yolo:.3f}, EN: {max_en:.3f})'
                )
            else:
                result['overall_confidence'] = round(max_en, 4)
                result['judgment'] = (
                    f'YOLO检测到候选区域但EfficientNet未确认 '
                    f'(YOLO最高: {max_yolo:.3f}, EN最高: {max_en:.3f})'
                )
        
        return result
    
    def _yolo_only_judgment(self, result, detections):
        """仅基于YOLO-World结果进行判定"""
        core_dets = [d for d in detections if d.get('is_core', False)]
        max_core_conf = max([d['confidence'] for d in core_dets], default=0)
        
        if max_core_conf >= 0.30:
            result['has_cooling_tower'] = True
            result['overall_confidence'] = max_core_conf
            result['judgment'] = f'YOLO高置信度检测到冷却塔 (置信度: {max_core_conf:.3f})'
        elif max_core_conf >= 0.15:
            result['has_cooling_tower'] = True
            result['overall_confidence'] = max_core_conf
            result['judgment'] = f'YOLO中等置信度检测到冷却塔 (置信度: {max_core_conf:.3f})'
        elif max_core_conf >= 0.05 and len(core_dets) >= 2:
            result['has_cooling_tower'] = True
            result['overall_confidence'] = max_core_conf
            result['judgment'] = f'YOLO多处低置信度检测 ({len(core_dets)}处)'
        else:
            result['judgment'] = f'YOLO未确认冷却塔 (最高核心置信度: {max_core_conf:.3f})'
        
        return result


# ============================================================
# 批量扫描引擎
# ============================================================

def get_image_files(input_dir):
    """获取目录中所有支持的图片文件"""
    supported_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
    image_files = []
    input_path = Path(input_dir)
    for f in sorted(input_path.rglob('*')):
        if f.suffix.lower() in supported_exts and f.is_file():
            image_files.append(str(f))
    return image_files


def load_mapping(mapping_file):
    """加载图片文件名与企业信息的映射关系"""
    if not mapping_file or not os.path.exists(mapping_file):
        return {}
    mapping = {}
    with open(mapping_file, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row.get('filename', row.get('文件名', ''))
            if filename:
                mapping[filename] = dict(row)
    print(f"[INFO] 加载映射文件: {len(mapping)} 条记录")
    return mapping


def batch_scan(pipeline, image_files, yolo_conf=0.05, en_threshold=0.5,
               save_annotated=False, output_dir=None, mapping=None):
    """批量扫描图片中的冷却塔"""
    total = len(image_files)
    all_results = []
    detected_count = 0
    confirmed_count = 0
    
    print(f"\n{'='*70}")
    print(f"开始批量扫描 (双模型流水线)")
    print(f"总图片数: {total}")
    print(f"YOLO置信度阈值: {yolo_conf}")
    print(f"EfficientNet分类阈值: {en_threshold}")
    print(f"{'='*70}\n")
    
    start_time = time.time()
    
    for i, image_path in enumerate(image_files):
        try:
            result = pipeline.scan_image(
                image_path, 
                yolo_conf=yolo_conf,
                en_threshold=en_threshold
            )
            
            # 关联企业信息
            if mapping:
                img_name = os.path.basename(image_path)
                enterprise_info = mapping.get(img_name, {})
                if not enterprise_info:
                    stem = Path(img_name).stem
                    enterprise_info = mapping.get(stem, {})
                if enterprise_info:
                    result['enterprise_info'] = enterprise_info
            
            all_results.append(result)
            
            if result['has_cooling_tower']:
                detected_count += 1
                if result.get('confirmed_regions'):
                    confirmed_count += 1
            
            # 保存标注图片
            if save_annotated and output_dir and result['has_cooling_tower']:
                save_annotated_image(image_path, result, output_dir)
            
            # 进度显示
            elapsed = time.time() - start_time
            speed = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (total - i - 1) / speed if speed > 0 else 0
            
            status = '✓ 确认' if result.get('confirmed_regions') else ('◎ 疑似' if result['has_cooling_tower'] else '✗ 未检测')
            print(f"[{i+1:>5}/{total}] {status} | 置信度: {result['overall_confidence']:.3f} | "
                  f"速度: {speed:.1f}张/秒 | 剩余: {eta:.0f}秒 | {os.path.basename(image_path)[:35]}")
            
        except Exception as e:
            print(f"[{i+1:>5}/{total}] ✗ 错误: {str(e)[:50]} | {os.path.basename(image_path)}")
            all_results.append({
                'image_path': image_path,
                'image_name': os.path.basename(image_path),
                'has_cooling_tower': False,
                'judgment': f'处理错误: {str(e)[:100]}',
                'overall_confidence': 0,
                'error': str(e),
            })
    
    total_time = time.time() - start_time
    
    print(f"\n{'='*70}")
    print(f"扫描完成!")
    print(f"总图片数: {total}")
    print(f"检测到冷却塔: {detected_count} ({detected_count/total*100:.1f}%)")
    if confirmed_count > 0:
        print(f"  其中双模型确认: {confirmed_count}")
        print(f"  其中仅YOLO检测: {detected_count - confirmed_count}")
    print(f"未检测到: {total - detected_count}")
    print(f"总耗时: {total_time:.1f}秒 ({total_time/60:.1f}分钟)")
    print(f"平均速度: {total/total_time:.1f}张/秒")
    print(f"{'='*70}")
    
    return all_results


def save_annotated_image(image_path, result, output_dir):
    """保存带标注的图片"""
    try:
        from PIL import ImageDraw, ImageFont
        
        annotated_dir = os.path.join(output_dir, 'annotated')
        os.makedirs(annotated_dir, exist_ok=True)
        
        img = Image.open(image_path).convert('RGB')
        draw = ImageDraw.Draw(img)
        
        # 绘制检测框
        for cls in result.get('en_classifications', []):
            bbox = cls.get('bbox', [])
            if len(bbox) == 4:
                color = 'green' if cls.get('confirmed', False) else 'yellow'
                draw.rectangle(bbox, outline=color, width=3)
                label = f"{cls.get('yolo_class', '')}: EN={cls.get('en_probability', 0):.2f}"
                draw.text((bbox[0], bbox[1] - 15), label, fill=color)
        
        # 如果没有EN分类结果，绘制YOLO检测框
        if not result.get('en_classifications'):
            for det in result.get('yolo_detections', []):
                bbox = det.get('bbox', [])
                if len(bbox) == 4:
                    color = 'cyan'
                    draw.rectangle(bbox, outline=color, width=2)
                    label = f"{det['class']}: {det['confidence']:.2f}"
                    draw.text((bbox[0], bbox[1] - 15), label, fill=color)
        
        save_path = os.path.join(annotated_dir, f'detected_{os.path.basename(image_path)}')
        img.save(save_path)
    except Exception as e:
        print(f"  [警告] 保存标注图片失败: {e}")


def save_results(results, output_dir):
    """保存扫描结果"""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # === CSV 汇总表 ===
    csv_path = os.path.join(output_dir, f'scan_results_{timestamp}.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        headers = [
            '图片文件名', '是否检测到冷却塔', '判定结果', '综合置信度',
            'YOLO检测数', 'EN确认区域数', '检测模式',
        ]
        has_mapping = any('enterprise_info' in r for r in results)
        if has_mapping:
            headers.extend(['户号', '户名', '用电地址', '行业分类'])
        writer.writerow(headers)
        
        for r in results:
            yolo_count = len(r.get('yolo_detections', []))
            en_confirmed = len(r.get('confirmed_regions', []))
            mode = '双模型' if r.get('en_classifications') else 'YOLO单模型'
            
            row = [
                r.get('image_name', ''),
                '是' if r.get('has_cooling_tower', False) else '否',
                r.get('judgment', ''),
                r.get('overall_confidence', 0),
                yolo_count,
                en_confirmed,
                mode,
            ]
            if has_mapping:
                info = r.get('enterprise_info', {})
                row.extend([
                    info.get('户号', ''),
                    info.get('户名', ''),
                    info.get('用电地址', ''),
                    info.get('行业分类', ''),
                ])
            writer.writerow(row)
    print(f"[保存] CSV汇总表: {csv_path}")
    
    # === JSON 详细结果 ===
    json_path = os.path.join(output_dir, f'scan_results_{timestamp}.json')
    detected = [r for r in results if r.get('has_cooling_tower', False)]
    summary = {
        'scan_time': timestamp,
        'total_images': len(results),
        'detected_cooling_tower': len(detected),
        'detection_rate': round(len(detected) / len(results) * 100, 1) if results else 0,
        'dual_model_confirmed': len([r for r in detected if r.get('confirmed_regions')]),
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({'summary': summary, 'results': results}, f, ensure_ascii=False, indent=2)
    print(f"[保存] JSON详细结果: {json_path}")
    
    # === 检测到冷却塔的企业列表 ===
    detected_csv = os.path.join(output_dir, f'detected_enterprises_{timestamp}.csv')
    with open(detected_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        headers = ['图片文件名', '判定结果', '综合置信度', 'EN确认区域数', '检测模式']
        has_mapping = any('enterprise_info' in r for r in detected)
        if has_mapping:
            headers.extend(['户号', '户名', '用电地址', '行业分类'])
        writer.writerow(headers)
        
        for r in sorted(detected, key=lambda x: x.get('overall_confidence', 0), reverse=True):
            row = [
                r.get('image_name', ''),
                r.get('judgment', ''),
                r.get('overall_confidence', 0),
                len(r.get('confirmed_regions', [])),
                '双模型' if r.get('en_classifications') else 'YOLO单模型',
            ]
            if has_mapping:
                info = r.get('enterprise_info', {})
                row.extend([
                    info.get('户号', ''),
                    info.get('户名', ''),
                    info.get('用电地址', ''),
                    info.get('行业分类', ''),
                ])
            writer.writerow(row)
    print(f"[保存] 检测到冷却塔的企业列表: {detected_csv}")


def main():
    parser = argparse.ArgumentParser(
        description='冷却塔批量扫描工具 V2 - YOLO-World + TowerScout EfficientNet 双模型流水线',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 双模型流水线扫描（推荐）
  python3 batch_scan_v2.py --input_dir ./images --output_dir ./results
  
  # 高精度 + 保存标注图 + 企业映射
  python3 batch_scan_v2.py --input_dir ./images --output_dir ./results \\
      --save_annotated --mapping enterprise_mapping.csv
  
  # 仅YOLO-World（无EfficientNet权重时）
  python3 batch_scan_v2.py --input_dir ./images --output_dir ./results --yolo_only
  
  # 仅EfficientNet（已裁剪的小图）
  python3 batch_scan_v2.py --input_dir ./images --output_dir ./results --en_only

映射CSV格式:
  filename,户号,户名,用电地址,行业分类
  img001.jpg,3105000863976,上海XX公司,上海市浦东新区XX路,制造业
        """
    )
    
    parser.add_argument('--input_dir', type=str, required=True, help='输入图片文件夹路径')
    parser.add_argument('--output_dir', type=str, required=True, help='输出结果文件夹路径')
    parser.add_argument('--yolo_conf', type=float, default=0.05, help='YOLO检测置信度阈值 (默认: 0.05)')
    parser.add_argument('--en_threshold', type=float, default=0.5, help='EfficientNet分类阈值 (默认: 0.5)')
    parser.add_argument('--en_weights', type=str, default=None, help='EfficientNet权重路径 (默认: weights/b5_unweighted_best.pt)')
    parser.add_argument('--yolo_model_size', type=str, default='s', choices=['s', 'm', 'l', 'x'], help='YOLO模型大小 (默认: s)')
    parser.add_argument('--save_annotated', action='store_true', help='保存带检测框的标注图片')
    parser.add_argument('--mapping', type=str, default=None, help='图片-企业映射CSV文件路径')
    parser.add_argument('--device', type=str, default=None, help='运行设备: cpu, cuda (默认: 自动)')
    parser.add_argument('--yolo_only', action='store_true', help='仅使用YOLO-World（跳过EfficientNet）')
    parser.add_argument('--en_only', action='store_true', help='仅使用EfficientNet（适合已裁剪的小图）')
    
    args = parser.parse_args()
    
    # 验证输入
    if not os.path.isdir(args.input_dir):
        print(f"[错误] 输入目录不存在: {args.input_dir}")
        sys.exit(1)
    
    image_files = get_image_files(args.input_dir)
    if not image_files:
        print(f"[错误] 在 {args.input_dir} 中未找到图片文件")
        sys.exit(1)
    
    print(f"[INFO] 找到 {len(image_files)} 张图片")
    
    # 设备
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] 运行设备: {device}")
    
    # EfficientNet 权重路径
    en_weights = args.en_weights
    if not en_weights:
        # 默认路径
        script_dir = os.path.dirname(os.path.abspath(__file__))
        en_weights = os.path.join(script_dir, 'weights', 'b5_unweighted_best.pt')
    
    # 构建流水线
    pipeline = DualModelPipeline(
        yolo_model_size=args.yolo_model_size,
        en_weights_path=en_weights,
        device=device,
        yolo_only=args.yolo_only,
        en_only=args.en_only,
    )
    
    # 加载映射
    mapping = load_mapping(args.mapping)
    
    # 执行批量扫描
    results = batch_scan(
        pipeline=pipeline,
        image_files=image_files,
        yolo_conf=args.yolo_conf,
        en_threshold=args.en_threshold,
        save_annotated=args.save_annotated,
        output_dir=args.output_dir,
        mapping=mapping,
    )
    
    # 保存结果
    save_results(results, args.output_dir)
    
    print(f"\n[完成] 所有结果已保存到: {args.output_dir}")


if __name__ == '__main__':
    main()
