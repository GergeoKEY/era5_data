import re
import glob
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

class RayLogVisualizerV4:
    def __init__(self):
        self.data = {} 
        self.sorted_epochs = []

    def parse_log_content(self, content, epoch_label):
        """
        V4 解析器：针对 Ray 复杂的 Suboperator 嵌套结构
        """
        stats = {
            'io_wait': 0.0,      # Disk Wait
            'cpu_process': 0.0,  # Decode/Map
            'shuffle': 0.0,      # Shuffle
            'block_mean': 0.0,   # 用于分布图
            'block_min': 0.0,
            'block_max': 0.0,
            'spilled_mb': 0.0
        }
        
        lines = content.split('\n')
        current_subop = None
        
        # 临时变量
        subop0_wall = 0.0
        subop0_cpu = 0.0
        subop1_wall = 0.0
        
        # 提取全局 Spill
        spill_match = re.search(r'\* Spilled to disk: ([\d\.]+)MB', content)
        if spill_match:
            stats['spilled_mb'] = float(spill_match.group(1))

        for line in lines:
            line = line.strip()
            
            # 1. 识别 Suboperator 头
            if line.startswith("Suboperator"):
                if "Suboperator 0" in line:
                    current_subop = 0
                elif "Suboperator 1" in line:
                    current_subop = 1
                else:
                    current_subop = -1
                continue

            # 2. 提取时间指标
            if current_subop is not None:
                if line.startswith("* Remote wall time:"):
                    # 提取 total (用于堆叠图)
                    m_tot = re.search(r'([\d\.]+)s total', line)
                    total_val = float(m_tot.group(1)) if m_tot else 0.0
                    
                    if current_subop == 0:
                        subop0_wall = total_val
                        # 提取分布数据 (min, max, mean)
                        # 格式: 379.04s min, 379.04s max, 379.04s mean
                        def extract_stat(key):
                            # 匹配 "数值+单位 key"
                            m = re.search(r'([\d\.]+)(us|ms|s) ' + key, line)
                            if m:
                                val = float(m.group(1))
                                unit = m.group(2)
                                if unit == 'ms': val /= 1000
                                elif unit == 'us': val /= 1000000
                                return val
                            return 0.0
                        
                        stats['block_min'] = extract_stat('min')
                        stats['block_max'] = extract_stat('max')
                        stats['block_mean'] = extract_stat('mean')
                        
                    elif current_subop == 1:
                        subop1_wall = total_val

                if line.startswith("* Remote cpu time:"):
                    m_tot = re.search(r'([\d\.]+)s total', line)
                    total_val = float(m_tot.group(1)) if m_tot else 0.0
                    
                    if current_subop == 0:
                        subop0_cpu = total_val

        # 3. 计算最终指标
        # Suboperator 0 (Map/Read): Wall - CPU = IO Wait
        # 注意：热启动时 Wall 可能略小于 CPU (多核并行)，此时 IO Wait = 0
        io_wait = max(0, subop0_wall - subop0_cpu)
        cpu_proc = subop0_cpu
        
        # Suboperator 1 (Shuffle): 全部视为开销
        shuffle = subop1_wall
        
        stats['io_wait'] = io_wait
        stats['cpu_process'] = cpu_proc
        stats['shuffle'] = shuffle
        
        print(f"[{epoch_label}] 解析结果 -> IO Wait: {io_wait:.2f}s, CPU: {cpu_proc:.2f}s, Shuffle: {shuffle:.2f}s")
        
        self.data[epoch_label] = stats
        
    def load_dir(self, log_dir):
        path = Path(log_dir)
        files = list(path.glob("ray_stats_epoch_*.txt"))
        
        if not files:
            print("未找到日志文件")
            return

        # 按文件名中的数字排序
        files.sort(key=lambda f: int(re.search(r'epoch_(\d+)', f.name).group(1)))
        
        for f in files:
            match = re.search(r'epoch_(\d+)', f.name)
            epoch_num = int(match.group(1))
            epoch_label = f"Epoch {epoch_num}"
            
            with open(f, 'r') as file:
                self.parse_log_content(file.read(), epoch_label)
                self.sorted_epochs.append(epoch_label)

    def plot_latency_breakdown(self, save_path="./ray_logs/ray_breakdown.png"):
        """图 1: 堆叠柱状图 (Total Time Breakdown)"""
        labels = self.sorted_epochs
        io = [self.data[l]['io_wait'] for l in labels]
        cpu = [self.data[l]['cpu_process'] for l in labels]
        shuf = [self.data[l]['shuffle'] for l in labels]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(labels))
        w = 0.5
        
        # 绘制堆叠
        p1 = ax.bar(x, io, w, label='Disk I/O Wait (Cold Start)', color='#D32F2F', edgecolor='black', alpha=0.9)
        p2 = ax.bar(x, cpu, w, bottom=io, label='CPU Processing (Decode/Map)', color='#1976D2', edgecolor='black', alpha=0.9)
        p3 = ax.bar(x, shuf, w, bottom=np.array(io)+np.array(cpu), label='Shuffle Overhead', color='#FBC02D', edgecolor='black', hatch='//')
        
        ax.set_ylabel('Total Time (s)')
        ax.set_title('Ray Data Breakdown: Cold vs Warm', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # 标注数值
        for i in range(len(labels)):
            if io[i] > 10: ax.text(i, io[i]/2, "", ha='center', color='white', fontweight='bold')
            if cpu[i] > 10: ax.text(i, io[i] + cpu[i]/2, "", ha='center', color='white', fontweight='bold')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"Saved {save_path}")

    def plot_distribution_change(self, save_path="./ray_logs/ray_dist.png"):
        """图 2: 时延分布变化 (Mean + Range)"""
        labels = self.sorted_epochs
        means = np.array([self.data[l]['block_mean'] for l in labels])
        mins = np.array([self.data[l]['block_min'] for l in labels])
        maxs = np.array([self.data[l]['block_max'] for l in labels])
        
        # 防止 0 值导致 log 错误
        epsilon = 1e-6
        means = np.maximum(means, epsilon)
        mins = np.maximum(mins, epsilon)
        maxs = np.maximum(maxs, epsilon)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(labels))
        
        # 绘制“蜡烛图”风格的 Range
        # 竖线: Min 到 Max
        ax.vlines(x, mins, maxs, color='gray', linewidth=2, label='Min-Max Range')
        # 横线: Min 和 Max 的端点
        ax.hlines(mins, x-0.1, x+0.1, color='gray', linewidth=2)
        ax.hlines(maxs, x-0.1, x+0.1, color='gray', linewidth=2)
        
        # 绘制 Mean 点
        ax.plot(x, means, 'o-', color='#2E7D32', markersize=8, linewidth=2, label='Mean Latency')
        
        # 设置对数轴以便观察数量级变化
        ax.set_yscale('log')
        ax.set_ylabel('Block Latency (seconds) [Log Scale]')
        ax.set_title('Data Access Latency Distribution (Disk vs Cache)', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.grid(True, which="both", alpha=0.2)
        
        # 背景色带区分区域
        # 假设 > 1s 为 IO Bound, < 0.1s 为 Cache Bound
        # (这里的阈值根据你的日志数据：冷启动 block mean 约为 148s-379s? 不对，那是 Total)
        # 注意：Ray 日志里的 mean 是 per-block mean，如果只有一个 block，mean = total
        # 你的日志显示 1 block produced，所以 mean = total。
        
        ax.legend()
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"Saved {save_path}")

if __name__ == "__main__":
    # 使用示例：创建一个测试文件验证解析
    # 实际使用时，请将日志保存到文件并指向目录
    
    viz = RayLogVisualizerV4()
    viz.load_dir("./ray_logs") # 修改为你的实际目录
    viz.plot_latency_breakdown()
    viz.plot_distribution_change()
