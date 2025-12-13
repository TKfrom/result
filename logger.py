import csv
import os
from datetime import datetime
import numpy as np


class TrainingLogger:
    """训练日志记录器，支持CSV格式保存"""

    def __init__(self, log_dir='logs', experiment_name=None):
        """
        初始化日志记录器

        Args:
            log_dir: 日志保存目录
            experiment_name: 实验名称，如果为None则使用时间戳
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        # 生成实验名称
        if experiment_name is None:
            experiment_name = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.experiment_name = experiment_name

        # CSV文件路径
        self.csv_path = os.path.join(log_dir, f'{experiment_name}.csv')

        # 初始化CSV文件
        self.fieldnames = [
            'episode',
            'epsilon',
            'time_step',
            'total_reward',
            'loss',
            'avg_q_value',
            'test_avg_time',
            'timestamp'
        ]

        # 创建CSV文件并写入表头
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()

        print(f'[Logger] 日志文件创建: {self.csv_path}')

        # 内存缓存
        self.episode_data = {}
        self.loss_buffer = []
        self.q_value_buffer = []

    def log_step(self, loss=None, q_value=None):
        """
        记录每个训练步骤的数据

        Args:
            loss: 当前步骤的损失值
            q_value: 当前步骤的平均Q值
        """
        if loss is not None:
            self.loss_buffer.append(loss)
        if q_value is not None:
            self.q_value_buffer.append(q_value)

    def log_episode(self, episode, epsilon, time_step, total_reward, test_avg_time=None):
        """
        记录一个episode的数据并写入CSV

        Args:
            episode: episode编号
            epsilon: 当前epsilon值
            time_step: 当前episode的时间步数
            total_reward: 当前episode的总奖励
            test_avg_time: 测试时的平均时间步数（可选）
        """
        # 计算平均loss和Q值
        avg_loss = np.mean(self.loss_buffer) if self.loss_buffer else 0.0
        avg_q = np.mean(self.q_value_buffer) if self.q_value_buffer else 0.0

        # 准备数据
        data = {
            'episode': episode,
            'epsilon': epsilon,
            'time_step': time_step,
            'total_reward': total_reward,
            'loss': avg_loss,
            'avg_q_value': avg_q,
            'test_avg_time': test_avg_time if test_avg_time is not None else '',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        # 写入CSV
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(data)

        # 清空缓存
        self.loss_buffer = []
        self.q_value_buffer = []

        return data

    def get_log_path(self):
        """返回CSV日志文件路径"""
        return self.csv_path

    def save_summary(self, best_time_step, total_episodes):
        """
        保存训练总结信息

        Args:
            best_time_step: 最佳时间步数
            total_episodes: 总episode数
        """
        summary_path = os.path.join(self.log_dir, f'{self.experiment_name}_summary.txt')
        with open(summary_path, 'w') as f:
            f.write(f'实验名称: {self.experiment_name}\n')
            f.write(f'总Episodes: {total_episodes}\n')
            f.write(f'最佳时间步数: {best_time_step}\n')
            f.write(f'结束时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
        print(f'[Logger] 训练总结已保存: {summary_path}')
