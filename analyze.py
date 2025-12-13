#!/usr/bin/env python
"""
快速分析训练日志的脚本
用法: python analyze.py [csv_file_path]
"""

import sys
import os
from visualizer import visualize_from_csv, TrainingVisualizer


def main():
    if len(sys.argv) < 2:
        # 查找logs目录下最新的CSV文件
        log_dir = 'logs'
        if not os.path.exists(log_dir):
            print('错误: logs目录不存在')
            print('用法: python analyze.py <csv_file_path>')
            return

        csv_files = [f for f in os.listdir(log_dir) if f.endswith('.csv')]
        if not csv_files:
            print('错误: logs目录下没有CSV文件')
            return

        # 使用最新的文件
        csv_files.sort(key=lambda x: os.path.getmtime(os.path.join(log_dir, x)), reverse=True)
        csv_path = os.path.join(log_dir, csv_files[0])
        print(f'使用最新的日志文件: {csv_path}')
    else:
        csv_path = sys.argv[1]

    if not os.path.exists(csv_path):
        print(f'错误: 文件不存在: {csv_path}')
        return

    # 生成可视化
    visualize_from_csv(csv_path)

    # 显示交互式图表
    print('\n显示交互式图表...')
    vis = TrainingVisualizer(csv_path)
    vis.plot_training_curves(show=True)
    vis.plot_statistics(show=True)


if __name__ == '__main__':
    main()
