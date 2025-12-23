import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

class RayLogVisualizerV5:
    def __init__(self):
        self.data = {} 
        self.sorted_epochs = []

    def extract_time_value(self, line, key="total"):
        """
        辅助函数：从 Ray 日志行提取时间值
        支持 total, mean, min, max
        自动处理 s, ms, us 单位
        """
        # 匹配模式: 数值+单位+空格+key
        # 例如 key="total", line="... 277.99s total"
        # 例如 key="mean", line="... 3.86s mean"
        pattern = r'([\d\.]+)(us|ms|s)\s+' + key
        match = re.search(pattern, line)
        if match:
            val = float(match.group(1))
            unit = match.group(2)
            if unit == 'ms': val /= 1000.0
            elif unit == 'us': val /= 1000000.0
            return val
        return 0.0

    def parse_log_content(self, content, epoch_label):
        """
        V5 解析器：针对去除了 Shuffle 后的 Fused Map Operator
        """
        stats = {
            'io_wait': 0.0,      # Wall - CPU
            'cpu_process': 0.0,  # CPU Time
            'shuffle': 0.0,      # (本实验中变为了0或隐含在CPU中)
            'block_mean': 0.0,   
            'block_min': 0.0,
            'block_max': 0.0,
            'spilled_mb': 0.0
        }
        
        # 1. 提取全局 Spill (如果有)
        spill_match = re.search(r'\* Spilled to disk: ([\d\.]+)MB', content)
        if spill_match:
            stats['spilled_mb'] = float(spill_match.group(1))

        # 2. 分割 Operator
        operators = content.split('Operator ')
        
        # 临时变量
        op_wall_total = 0.0
        op_cpu_total = 0.0
        
        for op in operators:
            if not op.strip(): continue
            lines = op.split('\n')
            header = lines[0].lower()
            
            # 我们主要关注那个耗时最长的 Map 算子 (fetch_and_prepare...)
            # 通常是 Operator 1
            if 'map' in header and 'fetch' in header:
                for line in lines:
                    if '* Remote wall time:' in line:
                        op_wall_total = self.extract_time_value(line, "total")
                        # 提取分布数据
                        stats['block_mean'] = self.extract_time_value(line, "mean")
                        stats['block_max'] = self.extract_time_value(line, "max")
                        stats['block_min'] = self.extract_time_value(line, "min")
                        
                    if '* Remote cpu time:' in line:
                        op_cpu_total = self.extract_time_value(line, "total")

        # 3. 计算最终指标
        # 逻辑：对于 Fused Operator
        # Wall Time = IO Wait + CPU Time (理想模型)
        # 所以 IO Wait = Wall - CPU
        
        # 处理多核并行可能导致 CPU > Wall 的微小误差
        io_wait = max(0, op_wall_total - op_cpu_total)
        cpu_proc = op_cpu_total
        
        stats['io_wait'] = io_wait
        stats['cpu_process'] = cpu_proc
        
        # 打印调试信息，让你放心
        print(f"[{epoch_label}] Raw Wall: {op_wall_total:.2f}s, Raw CPU: {op_cpu_total:.2f}s")
        print(f"    -> 解析结果: IO Wait (Red): {io_wait:.2f}s, CPU (Blue): {cpu_proc:.2f}s")
        
        self.data[epoch_label] = stats

    def load_dir(self, log_dir):
        path = Path(log_dir)
        files = list(path.glob("ray_stats_epoch_*.txt"))
        
        if not files:
            print("未找到日志文件，请检查路径")
            return

        # 排序
        files.sort(key=lambda f: int(re.search(r'epoch_(\d+)', f.name).group(1)))
        
        for f in files:
            match = re.search(r'epoch_(\d+)', f.name)
            epoch_num = int(match.group(1))
            epoch_label = f"Epoch {epoch_num}"
            
            with open(f, 'r') as file:
                self.parse_log_content(file.read(), epoch_label)
                self.sorted_epochs.append(epoch_label)

    def plot_latency_breakdown(self, save_path="./ray_logs/ray_breakdown.png"):
        labels = self.sorted_epochs
        io = [self.data[l]['io_wait'] for l in labels]
        cpu = [self.data[l]['cpu_process'] for l in labels]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(labels))
        w = 0.6
        
        # 堆叠图：底座是 IO，上面是 CPU
        p1 = ax.bar(x, io, w, label='Disk I/O Wait (Bottleneck)', color='#D32F2F', edgecolor='black', alpha=0.9)
        p2 = ax.bar(x, cpu, w, bottom=io, label='CPU Processing (Decode/Map)', color='#1976D2', edgecolor='black', alpha=0.9)
        
        ax.set_ylabel('Total Time (s)')
        ax.set_title('Latency Breakdown: IO Wait vs CPU Processing', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # 标注
        for i in range(len(labels)):
            if io[i] > 10: 
                ax.text(i, io[i]/2, "", ha='center', color='white', fontweight='bold')
            if cpu[i] > 10: 
                ax.text(i, io[i] + cpu[i]/2, "", ha='center', color='white', fontweight='bold')
            
            # 标注总高度
            total = io[i] + cpu[i]
            ax.text(i, total + 5, f"{total:.0f}s", ha='center', fontweight='bold', fontsize=9)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"Saved {save_path}")

    def plot_distribution_change(self, save_path="./ray_logs/ray_dist.png"):
        labels = self.sorted_epochs
        means = np.array([self.data[l]['block_mean'] for l in labels])
        mins = np.array([self.data[l]['block_min'] for l in labels])
        maxs = np.array([self.data[l]['block_max'] for l in labels])
        
        # Epsilon 修正，防止 log(0)
        epsilon = 1e-4
        means = np.maximum(means, epsilon)
        mins = np.maximum(mins, epsilon)
        maxs = np.maximum(maxs, epsilon)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(labels))
        
        # 绘制 Range
        ax.vlines(x, mins, maxs, color='gray', linewidth=2, label='Min-Max Range')
        ax.hlines(mins, x-0.1, x+0.1, color='gray', linewidth=2)
        ax.hlines(maxs, x-0.1, x+0.1, color='gray', linewidth=2)
        
        # 绘制 Mean
        ax.plot(x, means, 'o-', color='#2E7D32', markersize=8, linewidth=2, label='Mean Latency')
        
        ax.set_yscale('log')
        ax.set_ylabel('Per-Block Latency (seconds) [Log Scale]')
        ax.set_title('Data Access Latency Distribution', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45)
        ax.grid(True, which="both", alpha=0.2)
        
        # 标注区域
        for i, val in enumerate(means):
            if val > 1.0:
                ax.text(i, val*1.5, "Disk", ha='center', color='red', fontsize=9, fontweight='bold')
            elif val < 0.1:
                # 注意：如果Map融合了，这里的mean其实包含了CPU时间
                # 所以即使是内存读取，时间也可能是几百毫秒（主要是CPU）
                # 我们可以标注 "Cache/CPU"
                pass 

        ax.legend()
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"Saved {save_path}")

if __name__ == "__main__":
    viz = RayLogVisualizerV5()
    viz.load_dir("./ray_logs") 
    viz.plot_latency_breakdown()
    viz.plot_distribution_change()
