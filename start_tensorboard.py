#!/usr/bin/env python3
"""
TensorBoard启动脚本 - 适用于PyCharm远程环境
"""

import subprocess
import sys
import time
from pathlib import Path

def start_tensorboard():
    """启动TensorBoard"""
    
    # 检查日志目录
    log_dir = Path("runs/kaist_unified_experiments")
    if not log_dir.exists():
        print(f"创建日志目录: {log_dir}")
        log_dir.mkdir(parents=True, exist_ok=True)
    
    print("启动TensorBoard...")
    print(f"日志目录: {log_dir.absolute()}")
    print("访问地址: http://localhost:6006")
    print("按 Ctrl+C 停止")
    
    try:
        # 启动TensorBoard
        cmd = [
            sys.executable, "-m", "tensorboard.main",
            "--logdir", str(log_dir),
            "--port", "6006",
            "--host", "0.0.0.0",
            "--reload_interval", "30"  # 30秒刷新一次
        ]
        
        subprocess.run(cmd, check=True)
        
    except KeyboardInterrupt:
        print("\nTensorBoard已停止")
    except subprocess.CalledProcessError as e:
        print(f"启动失败: {e}")
        print("请确保已安装tensorboard: pip install tensorboard")

if __name__ == "__main__":
    start_tensorboard()