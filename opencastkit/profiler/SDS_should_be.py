import matplotlib.pyplot as plt
import numpy as np

def plot_before_after_comparison():
    """
    生成一张对比图：现状 (Current Architecture) vs 理想 (Semantic Data Service)
    基于您的 Ray 日志数据进行模拟
    """
    # === 数据准备 ===
    # 现状 (从您的日志提取)
    epochs = ['Epoch 0\n(Cold)', 'Epoch 1\n(Warm)', 'Epoch N\n(Warm)']
    
    # Before 数据
    io_wait_before = [158, 0, 0]
    cpu_proc_before = [220, 148, 148]
    shuffle_before = [73, 75, 75]
    
    # After 数据 (语义数据服务预期)
    # 假设：
    # 1. IO Wait -> Index Query (ms级，忽略)
    # 2. CPU -> Zero (服务端预计算)
    # 3. Shuffle -> Zero (服务端随机读)
    # 4. Network/Mem Transfer -> 取决于带宽，假设 5GB/s，20GB数据约 4s
    transfer_time_after = [4, 4, 4] 
    
    # === 绘图 ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    
    bar_width = 0.5
    x = np.arange(len(epochs))
    
    # --- 左图：现状 (Current) ---
    p1 = ax1.bar(x, io_wait_before, bar_width, label='Disk IO Wait', color='#D32F2F', edgecolor='black')
    p2 = ax1.bar(x, cpu_proc_before, bar_width, bottom=io_wait_before, label='CPU Processing', color='#1976D2', edgecolor='black')
    p3 = ax1.bar(x, shuffle_before, bar_width, bottom=np.array(io_wait_before)+np.array(cpu_proc_before), label='Physical Shuffle', color='#FBC02D', edgecolor='black', hatch='//')
    
    ax1.set_title('Current: Ray Dataset Pipeline', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Latency (seconds)', fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(epochs)
    ax1.grid(axis='y', alpha=0.3)
    
    # 标注总时间
    for i in range(len(epochs)):
        total = io_wait_before[i] + cpu_proc_before[i] + shuffle_before[i]
        ax1.text(i, total + 5, f"{total}s", ha='center', fontweight='bold')

    # --- 右图：理想 (Ideal) ---
    # 只有纯传输时间
    p4 = ax2.bar(x, transfer_time_after, bar_width, label='Memory/Net Transfer', color='#9C27B0', edgecolor='black')
    
    ax2.set_title('Ideal: Semantic Data Service', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(epochs)
    ax2.grid(axis='y', alpha=0.3)
    
    # 标注总时间
    for i in range(len(epochs)):
        total = transfer_time_after[i]
        ax2.text(i, total + 5, f"{total}s", ha='center', fontweight='bold', color='#9C27B0')
        
    # 添加性能提升倍数标注
    improvement = (io_wait_before[0] + cpu_proc_before[0] + shuffle_before[0]) / transfer_time_after[0]
    ax2.text(0.5, 300, f"Speedup: ~{improvement:.0f}x", ha='center', fontsize=16, fontweight='bold', color='red')

    # 合并图例
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(handles1 + handles2, labels1 + labels2, loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=4)
    
    plt.tight_layout()
    plt.savefig("./ray_logs/fig3_before_after_comparison.png", bbox_inches='tight', dpi=300)
    print("对比图已生成: fig3_before_after_comparison.png")

if __name__ == "__main__":
    plot_before_after_comparison()
