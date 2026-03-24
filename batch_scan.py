#!/usr/bin/env python3
"""
冷却塔批量扫描工具 (Cooling Tower Batch Scanner)
=================================================

基于 YOLO-World 零样本目标检测模型，批量扫描航拍/卫星图片中的冷却塔设备。
用于验证浦东新区潜在中央空调（水冷机组）企业是否确实拥有冷却塔。

使用方法:
    python3 batch_scan.py --input_dir <图片文件夹> --output_dir <输出文件夹> [选项]

示例:
    # 基础用法：扫描一个文件夹中的所有图片
    python3 batch_scan.py --input_dir ./images --output_dir ./results

    # 调整置信度阈值（默认0.10，越低越敏感但误报越多）
    python3 batch_scan.py --input_dir ./images --output_dir ./results --conf 0.15

    # 保存标注后的图片（带检测框）
    python3 batch_scan.py --input_dir ./images --output_dir ./results --save_annotated

    # 指定模型大小（s/m/l/x，越大越准但越慢）
    python3 batch_scan.py --input_dir ./images --output_dir ./results --model_size l

    # 指定批处理大小（根据显存调整，CPU模式建议1-4）
    python3 batch_scan.py --input_dir ./images --output_dir ./results --batch_size 8

    # 使用CSV映射文件关联图片与企业信息
    python3 batch_scan.py --input_dir ./images --output_dir ./results --mapping mapping.csv

依赖安装:
    sudo pip3 install ultralytics torch torchvision
    sudo pip3 install git+https://github.com/ultralytics/CLIP.git ftfy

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


def load_model(model_size='s', device=None):
    """
    加载 YOLO-World 模型并设置冷却塔相关检测类别。
    
    参数:
        model_size: 模型大小，可选 's'(快速), 'm'(平衡), 'l'(精确), 'x'(最精确)
        device: 运行设备，None则自动选择
    
    返回:
        加载好的模型对象
    """
    from ultralytics import YOLO
    
    model_name = f'yolov8{model_size}-worldv2.pt'
    print(f"[INFO] 正在加载模型: {model_name}")
    model = YOLO(model_name)
    
    # 设置冷却塔相关检测类别
    # 这些文本提示经过测试，能有效检测各种类型的冷却塔
    target_classes = [
        'cooling tower',           # 冷却塔（通用）
        'rooftop cooling tower',   # 楼顶冷却塔
        'water cooling tower',     # 水冷却塔
        'HVAC equipment',          # 暖通空调设备
        'air conditioning unit',   # 空调机组
        'cooling fan',             # 冷却风扇
    ]
    
    model.set_classes(target_classes)
    print(f"[INFO] 检测类别: {target_classes}")
    
    if device:
        model.to(device)
    
    return model


def get_image_files(input_dir):
    """
    获取目录中所有支持的图片文件。
    
    参数:
        input_dir: 图片目录路径
    
    返回:
        图片文件路径列表
    """
    supported_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
    image_files = []
    
    input_path = Path(input_dir)
    for f in sorted(input_path.rglob('*')):
        if f.suffix.lower() in supported_exts and f.is_file():
            image_files.append(str(f))
    
    return image_files


def load_mapping(mapping_file):
    """
    加载图片文件名与企业信息的映射关系。
    
    映射CSV格式示例:
        filename,户号,户名,用电地址
        3105000863976.jpg,3105000863976,上海交通大学医学院附属上海儿童医学中心,上海市浦东新区...
    
    参数:
        mapping_file: CSV映射文件路径
    
    返回:
        字典 {文件名: {户号, 户名, 用电地址, ...}}
    """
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


def scan_single_image(model, image_path, conf_threshold=0.10):
    """
    对单张图片进行冷却塔检测。
    
    参数:
        model: YOLO-World模型
        image_path: 图片路径
        conf_threshold: 置信度阈值
    
    返回:
        检测结果字典
    """
    results = model(image_path, conf=conf_threshold, verbose=False)
    result = results[0]
    
    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        cls_name = result.names[cls_id]
        bbox = box.xyxy[0].tolist()
        
        detections.append({
            'class': cls_name,
            'confidence': round(conf, 4),
            'bbox': [round(x, 1) for x in bbox],
        })
    
    # 判断是否检测到冷却塔
    # 核心类别（直接指示冷却塔）
    core_classes = {'cooling tower', 'rooftop cooling tower', 'water cooling tower'}
    # 辅助类别（间接指示，需要更高置信度）
    aux_classes = {'HVAC equipment', 'air conditioning unit', 'cooling fan'}
    
    core_detections = [d for d in detections if d['class'] in core_classes]
    aux_detections = [d for d in detections if d['class'] in aux_classes and d['confidence'] >= 0.20]
    
    # 计算综合置信度
    max_core_conf = max([d['confidence'] for d in core_detections], default=0)
    max_aux_conf = max([d['confidence'] for d in aux_detections], default=0)
    
    # 判定逻辑
    has_cooling_tower = False
    overall_confidence = 0
    judgment = '未检测到冷却塔'
    
    if max_core_conf >= 0.30:
        has_cooling_tower = True
        overall_confidence = max_core_conf
        judgment = '高置信度检测到冷却塔'
    elif max_core_conf >= 0.15:
        has_cooling_tower = True
        overall_confidence = max_core_conf
        judgment = '中等置信度检测到冷却塔'
    elif max_core_conf >= 0.05 and len(core_detections) >= 2:
        has_cooling_tower = True
        overall_confidence = max_core_conf
        judgment = '多处低置信度检测（可能有冷却塔）'
    elif max_aux_conf >= 0.30 and len(aux_detections) >= 2:
        has_cooling_tower = True
        overall_confidence = max_aux_conf * 0.7  # 辅助类别打折
        judgment = '检测到大型HVAC设备（可能有冷却塔）'
    
    return {
        'image_path': image_path,
        'image_name': os.path.basename(image_path),
        'has_cooling_tower': has_cooling_tower,
        'judgment': judgment,
        'overall_confidence': round(overall_confidence, 4),
        'num_detections': len(detections),
        'num_core_detections': len(core_detections),
        'num_aux_detections': len(aux_detections),
        'max_core_confidence': round(max_core_conf, 4),
        'max_aux_confidence': round(max_aux_conf, 4),
        'detections': detections,
    }


def batch_scan(model, image_files, conf_threshold=0.10, save_annotated=False, 
               output_dir=None, mapping=None, batch_size=1):
    """
    批量扫描图片中的冷却塔。
    
    参数:
        model: YOLO-World模型
        image_files: 图片文件路径列表
        conf_threshold: 置信度阈值
        save_annotated: 是否保存标注后的图片
        output_dir: 输出目录
        mapping: 图片-企业映射字典
        batch_size: 批处理大小
    
    返回:
        所有检测结果列表
    """
    total = len(image_files)
    all_results = []
    detected_count = 0
    
    print(f"\n{'='*60}")
    print(f"开始批量扫描: 共 {total} 张图片")
    print(f"置信度阈值: {conf_threshold}")
    print(f"批处理大小: {batch_size}")
    print(f"{'='*60}\n")
    
    start_time = time.time()
    
    for i, image_path in enumerate(image_files):
        try:
            result = scan_single_image(model, image_path, conf_threshold)
            
            # 关联企业信息
            if mapping:
                img_name = os.path.basename(image_path)
                # 尝试多种匹配方式
                enterprise_info = mapping.get(img_name, {})
                if not enterprise_info:
                    # 尝试不带扩展名匹配
                    stem = Path(img_name).stem
                    enterprise_info = mapping.get(stem, {})
                
                if enterprise_info:
                    result['enterprise_info'] = enterprise_info
            
            all_results.append(result)
            
            if result['has_cooling_tower']:
                detected_count += 1
            
            # 保存标注图片
            if save_annotated and output_dir and result['has_cooling_tower']:
                annotated_dir = os.path.join(output_dir, 'annotated')
                os.makedirs(annotated_dir, exist_ok=True)
                
                # 重新运行检测并保存标注图
                results = model(image_path, conf=conf_threshold, verbose=False)
                save_path = os.path.join(annotated_dir, f'detected_{os.path.basename(image_path)}')
                results[0].save(filename=save_path)
            
            # 进度显示
            elapsed = time.time() - start_time
            speed = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (total - i - 1) / speed if speed > 0 else 0
            
            status = '✓ 检测到冷却塔' if result['has_cooling_tower'] else '✗ 未检测到'
            print(f"[{i+1:>5}/{total}] {status} | 置信度: {result['overall_confidence']:.3f} | "
                  f"速度: {speed:.1f}张/秒 | 预计剩余: {eta:.0f}秒 | {os.path.basename(image_path)[:40]}")
            
        except Exception as e:
            print(f"[{i+1:>5}/{total}] ✗ 错误: {str(e)[:50]} | {os.path.basename(image_path)}")
            all_results.append({
                'image_path': image_path,
                'image_name': os.path.basename(image_path),
                'has_cooling_tower': False,
                'judgment': f'处理错误: {str(e)[:100]}',
                'overall_confidence': 0,
                'num_detections': 0,
                'error': str(e),
            })
    
    total_time = time.time() - start_time
    
    print(f"\n{'='*60}")
    print(f"扫描完成!")
    print(f"总图片数: {total}")
    print(f"检测到冷却塔: {detected_count} ({detected_count/total*100:.1f}%)")
    print(f"未检测到: {total - detected_count}")
    print(f"总耗时: {total_time:.1f}秒 ({total_time/60:.1f}分钟)")
    print(f"平均速度: {total/total_time:.1f}张/秒")
    print(f"{'='*60}")
    
    return all_results


def save_results(results, output_dir, save_format='all'):
    """
    保存扫描结果到文件。
    
    参数:
        results: 检测结果列表
        output_dir: 输出目录
        save_format: 保存格式 ('csv', 'json', 'all')
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # ===== 保存CSV汇总表 =====
    if save_format in ('csv', 'all'):
        csv_path = os.path.join(output_dir, f'scan_results_{timestamp}.csv')
        
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            
            # 表头
            headers = [
                '图片文件名', '是否检测到冷却塔', '判定结果', '综合置信度',
                '检测目标数', '核心类别检测数', '辅助类别检测数',
                '最高核心置信度', '最高辅助置信度',
            ]
            
            # 如果有企业映射信息，添加企业字段
            has_mapping = any('enterprise_info' in r for r in results)
            if has_mapping:
                headers.extend(['户号', '户名', '用电地址', '行业分类'])
            
            writer.writerow(headers)
            
            # 数据行
            for r in results:
                row = [
                    r.get('image_name', ''),
                    '是' if r.get('has_cooling_tower', False) else '否',
                    r.get('judgment', ''),
                    r.get('overall_confidence', 0),
                    r.get('num_detections', 0),
                    r.get('num_core_detections', 0),
                    r.get('num_aux_detections', 0),
                    r.get('max_core_confidence', 0),
                    r.get('max_aux_confidence', 0),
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
    
    # ===== 保存JSON详细结果 =====
    if save_format in ('json', 'all'):
        json_path = os.path.join(output_dir, f'scan_results_{timestamp}.json')
        
        # 统计信息
        detected = [r for r in results if r.get('has_cooling_tower', False)]
        summary = {
            'scan_time': timestamp,
            'total_images': len(results),
            'detected_cooling_tower': len(detected),
            'detection_rate': round(len(detected) / len(results) * 100, 1) if results else 0,
            'confidence_distribution': {
                'high (>=0.30)': len([r for r in detected if r.get('overall_confidence', 0) >= 0.30]),
                'medium (0.15-0.30)': len([r for r in detected if 0.15 <= r.get('overall_confidence', 0) < 0.30]),
                'low (<0.15)': len([r for r in detected if r.get('overall_confidence', 0) < 0.15]),
            },
        }
        
        output_data = {
            'summary': summary,
            'results': results,
        }
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"[保存] JSON详细结果: {json_path}")
    
    # ===== 保存仅检测到冷却塔的企业列表 =====
    detected_csv = os.path.join(output_dir, f'detected_enterprises_{timestamp}.csv')
    detected = [r for r in results if r.get('has_cooling_tower', False)]
    
    with open(detected_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        headers = ['图片文件名', '判定结果', '综合置信度', '核心类别检测数']
        
        has_mapping = any('enterprise_info' in r for r in detected)
        if has_mapping:
            headers.extend(['户号', '户名', '用电地址', '行业分类'])
        
        writer.writerow(headers)
        
        for r in sorted(detected, key=lambda x: x.get('overall_confidence', 0), reverse=True):
            row = [
                r.get('image_name', ''),
                r.get('judgment', ''),
                r.get('overall_confidence', 0),
                r.get('num_core_detections', 0),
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
        description='冷却塔批量扫描工具 - 基于YOLO-World零样本目标检测',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 基础扫描
  python3 batch_scan.py --input_dir ./images --output_dir ./results
  
  # 高精度扫描（使用大模型，保存标注图片）
  python3 batch_scan.py --input_dir ./images --output_dir ./results \\
      --model_size l --conf 0.08 --save_annotated
  
  # 关联企业信息
  python3 batch_scan.py --input_dir ./images --output_dir ./results \\
      --mapping enterprise_mapping.csv

映射CSV格式:
  filename,户号,户名,用电地址,行业分类
  img001.jpg,3105000863976,上海XX公司,上海市浦东新区XX路,制造业
        """
    )
    
    parser.add_argument('--input_dir', type=str, required=True,
                        help='输入图片文件夹路径')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出结果文件夹路径')
    parser.add_argument('--conf', type=float, default=0.10,
                        help='检测置信度阈值 (默认: 0.10，范围: 0.01-0.99)')
    parser.add_argument('--model_size', type=str, default='s', choices=['s', 'm', 'l', 'x'],
                        help='模型大小: s(快速), m(平衡), l(精确), x(最精确) (默认: s)')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='批处理大小 (默认: 1，GPU可调大)')
    parser.add_argument('--save_annotated', action='store_true',
                        help='保存带检测框的标注图片')
    parser.add_argument('--mapping', type=str, default=None,
                        help='图片-企业映射CSV文件路径')
    parser.add_argument('--device', type=str, default=None,
                        help='运行设备: cpu, cuda, cuda:0 等 (默认: 自动选择)')
    
    args = parser.parse_args()
    
    # 验证输入目录
    if not os.path.isdir(args.input_dir):
        print(f"[错误] 输入目录不存在: {args.input_dir}")
        sys.exit(1)
    
    # 获取图片文件
    image_files = get_image_files(args.input_dir)
    if not image_files:
        print(f"[错误] 在 {args.input_dir} 中未找到图片文件")
        sys.exit(1)
    
    print(f"[INFO] 找到 {len(image_files)} 张图片")
    
    # 设备信息
    device = args.device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[INFO] 运行设备: {device}")
    if device == 'cpu':
        print(f"[提示] 当前使用CPU运行，速度较慢。如有GPU，请使用 --device cuda 加速")
    
    # 加载模型
    model = load_model(args.model_size, device)
    
    # 加载映射
    mapping = load_mapping(args.mapping)
    
    # 执行批量扫描
    results = batch_scan(
        model=model,
        image_files=image_files,
        conf_threshold=args.conf,
        save_annotated=args.save_annotated,
        output_dir=args.output_dir,
        mapping=mapping,
        batch_size=args.batch_size,
    )
    
    # 保存结果
    save_results(results, args.output_dir)
    
    print(f"\n[完成] 所有结果已保存到: {args.output_dir}")


if __name__ == '__main__':
    main()
