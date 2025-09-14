#!/usr/bin/env python3
"""
简化的命令行接口，提供一键复现功能。

Usage:
    python -m code.cli reproduce [--fast] [--full]
    python -m code.cli check
"""

import argparse
import os
import sys
import subprocess
from pathlib import Path

def run_command(cmd, check=True):
    """运行命令并打印输出"""
    print(f"运行: {' '.join(cmd) if isinstance(cmd, list) else cmd}")
    result = subprocess.run(cmd, shell=True if isinstance(cmd, str) else False, 
                          capture_output=False, text=True)
    if check and result.returncode != 0:
        print(f"命令失败，退出码: {result.returncode}")
        sys.exit(result.returncode)
    return result

def cmd_reproduce(args):
    """执行复现流程"""
    print("开始一键复现...")
    
    # 设置模式
    if args.full:
        os.environ['FAST_RUN'] = '0'
        print("使用全量模式（所有模型×周次×种子）")
    else:
        os.environ['FAST_RUN'] = '1'
        print("使用快速模式（LogisticRegression + RandomForest，3个关键周次）")
    
    # 检查数据
    if not Path('anonymisedData').exists():
        if Path('anonymisedData.zip').exists():
            print("检测到 anonymisedData.zip，正在解压...")
            run_command("powershell -Command 'Expand-Archive -Path anonymisedData.zip -DestinationPath . -Force'")
        else:
            print("错误: 缺少 anonymisedData/ 目录或 anonymisedData.zip 文件")
            print("请将 OULAD 数据集放入 anonymisedData/ 目录")
            sys.exit(1)
    
    # 执行流水线
    steps = [
        ("预处理数据", "python code/preprocess_oulad.py"),
        ("训练与评估", "python code/train.py"),
        ("生成图表", "python code/visualize_results.py"),
        ("生成关键表格", "python code/generate_key_table.py"),
    ]
    
    for step_name, cmd in steps:
        print(f"\n[{step_name}]")
        run_command(cmd)
    
    # 检查产物
    artifacts = [
        "results.csv",
        "data/processed_oulad.pkl", 
        "paper_figures/auc_over_time_q2.png",
        "paper_figures/f1_score_over_time_q2.png",
        "table1_keypoints.tex"
    ]
    
    print("\n产物检查:")
    for artifact in artifacts:
        exists = Path(artifact).exists()
        status = "✓" if exists else "✗"
        print(f"  {status} {artifact}")
    
    print("\n复现完成！")

def cmd_check(args):
    """检查环境与产物状态"""
    print("环境检查:")
    
    # Python 版本
    import sys
    print(f"  Python: {sys.version}")
    
    # 依赖包
    try:
        import pandas, numpy, sklearn, torch, matplotlib
        print("  ✓ 核心依赖包已安装")
    except ImportError as e:
        print(f"  ✗ 缺少依赖包: {e}")
    
    # 数据目录
    data_status = "✓" if Path('anonymisedData').exists() else "✗"
    zip_status = "✓" if Path('anonymisedData.zip').exists() else "✗"
    print(f"  {data_status} anonymisedData/")
    print(f"  {zip_status} anonymisedData.zip")
    
    # 产物状态
    print("\n产物状态:")
    artifacts = [
        "results.csv",
        "data/processed_oulad.pkl",
        "paper_figures/",
        "table1_keypoints.tex"
    ]
    
    for artifact in artifacts:
        exists = Path(artifact).exists()
        status = "✓" if exists else "✗"
        print(f"  {status} {artifact}")

def main():
    parser = argparse.ArgumentParser(description="学生风险预测项目命令行工具")
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # reproduce 子命令
    reproduce_parser = subparsers.add_parser('reproduce', help='一键复现实验')
    reproduce_parser.add_argument('--fast', action='store_true', 
                                help='快速模式（默认，只跑关键模型和时间点）')
    reproduce_parser.add_argument('--full', action='store_true',
                                help='全量模式（所有模型×周次×种子）')
    reproduce_parser.set_defaults(func=cmd_reproduce)
    
    # check 子命令  
    check_parser = subparsers.add_parser('check', help='检查环境与产物状态')
    check_parser.set_defaults(func=cmd_check)
    
    args = parser.parse_args()
    
    if not hasattr(args, 'func'):
        parser.print_help()
        sys.exit(1)
    
    args.func(args)

if __name__ == '__main__':
    main()

