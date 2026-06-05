#!/usr/bin/env python3
"""
带进度条的检测脚本包装器
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from tqdm import tqdm
import threading
import queue


def count_images(source_dir):
    """统计图像数量"""
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    if Path(source_dir).is_file():
        return 1
    
    source_path = Path(source_dir)
    if not source_path.exists():
        return 0
    
    count = 0
    for ext in image_extensions:
        count += len(list(source_path.glob(f'*{ext}')))
        count += len(list(source_path.glob(f'*{ext.upper()}')))
    
    return count


def monitor_output_dir(output_dir, total_images, progress_queue):
    """监控输出目录，更新进度"""
    labels_dir = None
    possible_paths = [
        output_dir / 'labels',
        output_dir / 'results' / 'labels',
        output_dir / 'exp' / 'labels',
        output_dir / 'detect' / 'labels'
    ]
    
    # 等待标签目录创建
    while labels_dir is None:
        for path in possible_paths:
            if path.exists():
                labels_dir = path
                break
        if labels_dir is None:
            time.sleep(1)
    
    # 监控标签文件数量
    processed = 0
    while processed < total_images:
        try:
            current_files = len(list(labels_dir.glob('*.txt')))
            if current_files > processed:
                progress_queue.put(current_files - processed)
                processed = current_files
            time.sleep(0.5)
        except:
            time.sleep(1)


def run_detect_with_progress(args):
    """运行检测并显示进度条"""
    
    # 统计图像数量
    total_images = count_images(args.source)
    print(f"📊 总共需要处理 {total_images} 张图像")
    
    # 构建检测命令
    cmd = [
        'python', 'detect.py',
        '--weights', args.weights,
        '--source', args.source,
        '--img-size', str(args.img_size),
        '--conf-thres', str(args.conf_thres),
        '--iou-thres', str(args.iou_thres),
        '--project', args.project,
        '--name', args.name,
    ]
    
    if args.save_txt:
        cmd.append('--save-txt')
    if args.save_conf:
        cmd.append('--save-conf')
    if args.exist_ok:
        cmd.append('--exist-ok')
    
    # 创建输出目录
    output_dir = Path(args.project) / args.name
    
    # 启动检测进程
    print("🚀 开始检测...")
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True
    )
    
    # 创建进度条
    progress_bar = tqdm(
        total=total_images,
        desc="检测进度",
        unit="张",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
    )
    
    # 启动监控线程
    progress_queue = queue.Queue()
    monitor_thread = threading.Thread(
        target=monitor_output_dir,
        args=(output_dir, total_images, progress_queue)
    )
    monitor_thread.daemon = True
    monitor_thread.start()
    
    # 处理输出和进度更新
    try:
        while True:
            # 检查进程是否完成
            if process.poll() is not None:
                break
            
            # 更新进度条
            try:
                increment = progress_queue.get_nowait()
                progress_bar.update(increment)
            except queue.Empty:
                pass
            
            # 读取输出（避免缓冲区满）
            try:
                line = process.stdout.readline()
                if line and any(keyword in line.lower() for keyword in ['error', 'warning']):
                    tqdm.write(f"⚠️ {line.strip()}")
            except:
                pass
            
            time.sleep(0.1)
        
        # 确保进度条完成
        final_count = 0
        for path in [output_dir / 'labels', output_dir / 'results' / 'labels']:
            if path.exists():
                final_count = len(list(path.glob('*.txt')))
                break
        
        progress_bar.n = final_count
        progress_bar.refresh()
        progress_bar.close()
        
        # 检查结果
        return_code = process.wait()
        if return_code == 0:
            print(f"✅ 检测完成！处理了 {final_count} 张图像")
            return True
        else:
            print(f"❌ 检测失败，返回码: {return_code}")
            return False
            
    except KeyboardInterrupt:
        print("\n⏹️ 用户中断检测")
        process.terminate()
        progress_bar.close()
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, required=True, help='模型权重路径')
    parser.add_argument('--source', type=str, required=True, help='图像源路径')
    parser.add_argument('--img-size', type=int, default=640, help='推理尺寸')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='置信度阈值')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='NMS IoU阈值')
    parser.add_argument('--project', type=str, default='runs/detect', help='保存目录')
    parser.add_argument('--name', type=str, default='exp', help='实验名称')
    parser.add_argument('--save-txt', action='store_true', help='保存txt结果')
    parser.add_argument('--save-conf', action='store_true', help='保存置信度')
    parser.add_argument('--exist-ok', action='store_true', help='覆盖现有结果')
    
    args = parser.parse_args()
    
    success = run_detect_with_progress(args)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()