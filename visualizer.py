import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from matplotlib.animation import FuncAnimation
import numpy as np

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class TrainingVisualizer:
    """训练过程可视化工具"""

    def __init__(self, csv_path=None):
        """
        初始化可视化器

        Args:
            csv_path: CSV日志文件路径
        """
        self.csv_path = csv_path
        self.df = None
        if csv_path and os.path.exists(csv_path):
            self.load_data(csv_path)

    def load_data(self, csv_path):
        """加载CSV数据"""
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        print(f'[Visualizer] 已加载数据: {len(self.df)} episodes')
        return self.df

    def plot_training_curves(self, save_path=None, show=True):
        """
        绘制训练曲线（多子图）

        Args:
            save_path: 保存图片的路径
            show: 是否显示图片
        """
        if self.df is None or len(self.df) == 0:
            print('[Visualizer] 没有数据可供可视化')
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('DQN训练过程分析', fontsize=16, fontweight='bold')

        # 1. Time Step (存活时间)
        ax = axes[0, 0]
        ax.plot(self.df['episode'], self.df['time_step'],
                linewidth=1, alpha=0.6, label='每episode')
        if len(self.df) > 10:
            rolling_mean = self.df['time_step'].rolling(window=10).mean()
            ax.plot(self.df['episode'], rolling_mean,
                    linewidth=2, color='red', label='移动平均(10)')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Time Step')
        ax.set_title('存活时间步数')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. Total Reward
        ax = axes[0, 1]
        ax.plot(self.df['episode'], self.df['total_reward'],
                linewidth=1, alpha=0.6, label='每episode')
        if len(self.df) > 10:
            rolling_mean = self.df['total_reward'].rolling(window=10).mean()
            ax.plot(self.df['episode'], rolling_mean,
                    linewidth=2, color='green', label='移动平均(10)')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Total Reward')
        ax.set_title('总奖励')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 3. Epsilon衰减
        ax = axes[0, 2]
        ax.plot(self.df['episode'], self.df['epsilon'],
                linewidth=2, color='purple')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Epsilon')
        ax.set_title('探索率衰减')
        ax.grid(True, alpha=0.3)

        # 4. Loss
        ax = axes[1, 0]
        loss_data = self.df['loss'][self.df['loss'] > 0]
        if len(loss_data) > 0:
            ax.plot(loss_data.index, loss_data,
                    linewidth=1, alpha=0.6, label='Loss')
            if len(loss_data) > 10:
                rolling_mean = loss_data.rolling(window=10).mean()
                ax.plot(rolling_mean.index, rolling_mean,
                        linewidth=2, color='red', label='移动平均(10)')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Loss')
        ax.set_title('训练损失')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 5. Average Q Value
        ax = axes[1, 1]
        q_data = self.df['avg_q_value'][self.df['avg_q_value'] != 0]
        if len(q_data) > 0:
            ax.plot(q_data.index, q_data,
                    linewidth=1, alpha=0.6, label='Avg Q')
            if len(q_data) > 10:
                rolling_mean = q_data.rolling(window=10).mean()
                ax.plot(rolling_mean.index, rolling_mean,
                        linewidth=2, color='orange', label='移动平均(10)')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Average Q Value')
        ax.set_title('平均Q值')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 6. Test Performance
        ax = axes[1, 2]
        test_data = self.df[self.df['test_avg_time'].notna()]
        if len(test_data) > 0:
            ax.plot(test_data['episode'], test_data['test_avg_time'],
                    marker='o', linewidth=2, markersize=6, color='blue')
            ax.set_xlabel('Episode')
            ax.set_ylabel('Average Time Step')
            ax.set_title('测试性能（每100 episodes）')
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f'[Visualizer] 图表已保存: {save_path}')

        if show:
            plt.show()
        else:
            plt.close()

    def plot_statistics(self, save_path=None, show=True):
        """
        绘制统计信息

        Args:
            save_path: 保存路径
            show: 是否显示
        """
        if self.df is None or len(self.df) == 0:
            print('[Visualizer] 没有数据可供可视化')
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('训练统计分析', fontsize=16, fontweight='bold')

        # 1. Time Step分布
        ax = axes[0]
        ax.hist(self.df['time_step'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax.axvline(self.df['time_step'].mean(), color='red',
                   linestyle='--', linewidth=2, label=f'均值: {self.df["time_step"].mean():.2f}')
        ax.axvline(self.df['time_step'].median(), color='green',
                   linestyle='--', linewidth=2, label=f'中位数: {self.df["time_step"].median():.2f}')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('频数')
        ax.set_title('存活时间分布')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. Reward分布
        ax = axes[1]
        ax.hist(self.df['total_reward'], bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
        ax.axvline(self.df['total_reward'].mean(), color='red',
                   linestyle='--', linewidth=2, label=f'均值: {self.df["total_reward"].mean():.2f}')
        ax.axvline(self.df['total_reward'].median(), color='green',
                   linestyle='--', linewidth=2, label=f'中位数: {self.df["total_reward"].median():.2f}')
        ax.set_xlabel('Total Reward')
        ax.set_ylabel('频数')
        ax.set_title('总奖励分布')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f'[Visualizer] 统计图已保存: {save_path}')

        if show:
            plt.show()
        else:
            plt.close()

    def print_summary(self):
        """打印训练摘要"""
        if self.df is None or len(self.df) == 0:
            print('[Visualizer] 没有数据')
            return

        print('\n' + '=' * 50)
        print('训练摘要统计')
        print('=' * 50)
        print(f'总Episodes: {len(self.df)}')
        print(f'\n时间步数统计:')
        print(f'  最大值: {self.df["time_step"].max()}')
        print(f'  平均值: {self.df["time_step"].mean():.2f}')
        print(f'  中位数: {self.df["time_step"].median():.2f}')
        print(f'  标准差: {self.df["time_step"].std():.2f}')

        print(f'\n总奖励统计:')
        print(f'  最大值: {self.df["total_reward"].max():.2f}')
        print(f'  平均值: {self.df["total_reward"].mean():.2f}')
        print(f'  中位数: {self.df["total_reward"].median():.2f}')

        if 'test_avg_time' in self.df.columns:
            test_data = self.df[self.df['test_avg_time'].notna()]
            if len(test_data) > 0:
                print(f'\n测试性能统计:')
                print(f'  最佳测试成绩: {test_data["test_avg_time"].max():.2f}')
                print(f'  平均测试成绩: {test_data["test_avg_time"].mean():.2f}')

        print('=' * 50 + '\n')


def visualize_from_csv(csv_path, output_dir='visualizations'):
    """
    从CSV文件生成所有可视化图表

    Args:
        csv_path: CSV日志文件路径
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)

    vis = TrainingVisualizer(csv_path)
    vis.print_summary()

    # 生成训练曲线
    base_name = os.path.splitext(os.path.basename(csv_path))[0]
    vis.plot_training_curves(
        save_path=os.path.join(output_dir, f'{base_name}_curves.png'),
        show=False
    )

    # 生成统计图
    vis.plot_statistics(
        save_path=os.path.join(output_dir, f'{base_name}_statistics.png'),
        show=False
    )

    print(f'[Visualizer] 所有可视化图表已保存到: {output_dir}')


if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
        visualize_from_csv(csv_path)
    else:
        print('用法: python visualizer.py <csv_log_path>')
