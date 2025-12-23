# time_visualizer_fixed.py
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.patches import Rectangle
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from pathlib import Path
import sys

class TrainingTimeVisualizer:
    """训练时间可视化器 - 修复版"""
    
    def __init__(self, log_file):
        self.log_file = Path(log_file)
        self.data = self._load_data()
        self.df = self._prepare_dataframe()
        print(f"DataFrame 形状: {self.df.shape}")
        print(f"DataFrame 列: {list(self.df.columns)}")
        if not self.df.empty:
            print(f"数据预览:\n{self.df.head()}")
    
    def _load_data(self):
        """加载日志数据"""
        if not self.log_file.exists():
            raise FileNotFoundError(f"Log file not found: {self.log_file}")
        
        with open(self.log_file, 'r') as f:
            data = json.load(f)
        
        print(f"加载了 {len(data)} 个epoch的数据")
        if data:
            print(f"第一个epoch的键: {list(data[0].keys())}")
            if 'phases' in data[0]:
                print(f"第一个epoch的阶段数: {len(data[0]['phases'])}")
                if data[0]['phases']:
                    print(f"阶段示例: {list(data[0]['phases'].keys())[:5]}")
        return data
    
    def _prepare_dataframe(self):
        """准备DataFrame用于分析 - 修复版"""
        if not self.data:
            print("警告: 没有数据")
            return pd.DataFrame()
        
        rows = []
        for epoch_data in self.data:
            row = {
                "epoch": epoch_data.get("epoch", 0),
                "total_time": epoch_data.get("total_time", 0),
                "batch_size": epoch_data.get("batch_size", 0),
                "learning_rate": epoch_data.get("learning_rate", 0),
                "model_name": epoch_data.get("model_name", ""),
            }
            
            # 提取各阶段数据
            phases = epoch_data.get("phases", {})
            if phases:
                for phase, phase_data in phases.items():
                    if isinstance(phase_data, dict):
                        row[f"{phase}_time"] = phase_data.get("duration", 0)
                        row[f"{phase}_percentage"] = phase_data.get("percentage", 0)
                    else:
                        row[f"{phase}_time"] = phase_data
                        row[f"{phase}_percentage"] = 0
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # 如果没有阶段数据，直接返回基本数据
        phase_cols = [col for col in df.columns if col.endswith('_percentage')]
        if not phase_cols:
            print("警告: 日志中没有阶段数据")
            # 添加占位符列，避免后续错误
            df["io_percentage"] = 0
            df["compute_percentage"] = 0
            df["io_time"] = 0
            df["compute_time"] = 0
            return df
        
        print(f"找到 {len(phase_cols)} 个阶段列")
        
        # 计算IO和Compute的汇总
        io_keywords = ["data", "io", "loading", "preprocess", "transfer", "fetch", "batch_data", "dataset"]
        compute_keywords = ["forward", "backward", "compute", "model", "optimizer", "graph", "training"]
        
        # 分类IO和Compute
        io_cols = []
        compute_cols = []
        other_cols = []
        
        for col in phase_cols:
            phase_name = col.replace('_percentage', '')
            phase_lower = phase_name.lower()
            
            if any(keyword in phase_lower for keyword in io_keywords):
                io_cols.append(col)
            elif any(keyword in phase_lower for keyword in compute_keywords):
                compute_cols.append(col)
            else:
                other_cols.append(col)
        
        print(f"IO阶段: {len(io_cols)}, 计算阶段: {len(compute_cols)}, 其他阶段: {len(other_cols)}")
        
        # 计算汇总
        if io_cols:
            time_cols = [c.replace('_percentage', '_time') for c in io_cols]
            existing_time_cols = [c for c in time_cols if c in df.columns]
            if existing_time_cols:
                df["io_time"] = df[existing_time_cols].sum(axis=1, min_count=1).fillna(0)
            else:
                df["io_time"] = 0
        else:
            df["io_time"] = 0
            
        if compute_cols:
            time_cols = [c.replace('_percentage', '_time') for c in compute_cols]
            existing_time_cols = [c for c in time_cols if c in df.columns]
            if existing_time_cols:
                df["compute_time"] = df[existing_time_cols].sum(axis=1, min_count=1).fillna(0)
            else:
                df["compute_time"] = 0
        else:
            df["compute_time"] = 0
        
        # 计算百分比，避免除零错误
        def safe_divide(a, b):
            with np.errstate(divide='ignore', invalid='ignore'):
                result = np.where(b != 0, a / b * 100, 0)
            return result
        
        df["io_percentage"] = safe_divide(df["io_time"], df["total_time"])
        df["compute_percentage"] = safe_divide(df["compute_time"], df["total_time"])
        
        # 确保没有NaN值
        df["io_percentage"] = df["io_percentage"].fillna(0)
        df["compute_percentage"] = df["compute_percentage"].fillna(0)
        
        return df
    
    def plot_simple_time_chart(self, save_path=None):
        """绘制简单的时间图表 - 用于调试"""
        if len(self.df) == 0:
            print("没有数据")
            return None
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if "epoch" in self.df.columns and "total_time" in self.df.columns:
            epochs = self.df["epoch"]
            times = self.df["total_time"]
            
            bars = ax.bar(epochs, times, color='skyblue', alpha=0.7)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Total Time (seconds)")
            ax.set_title("Training Time per Epoch")
            ax.grid(True, alpha=0.3, axis='y')
            
            # 添加数值标签
            for bar, time_val in zip(bars, times):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{time_val:.1f}s', ha='center', va='bottom', fontsize=9)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"简单图表已保存到: {save_path}")
            
            plt.show()
            return fig
        else:
            print("没有epoch或total_time数据")
            return None
    
    def create_detailed_report(self, save_path=None):
        """生成详细报告 - 修复版"""
        
        report = []
        report.append("=" * 60)
        report.append("TRAINING TIME ANALYSIS REPORT")
        report.append("=" * 60)
        report.append(f"\nLog File: {self.log_file}")
        
        if len(self.data) > 0:
            report.append(f"Experiment: {self.data[0].get('model_name', 'Unknown')}")
            report.append(f"Total Epochs: {len(self.df)}")
            if 'batch_size' in self.df.columns and not self.df.empty:
                report.append(f"Batch Size: {self.df['batch_size'].iloc[0]}")
            if 'learning_rate' in self.df.columns and not self.df.empty:
                report.append(f"Learning Rate: {self.df['learning_rate'].iloc[0]}")
            
            # 总体统计
            report.append("\n" + "-" * 60)
            report.append("OVERALL STATISTICS:")
            report.append("-" * 60)
            
            if 'total_time' in self.df.columns:
                total_training_time = self.df["total_time"].sum()
                report.append(f"Total Training Time: {total_training_time:.2f} seconds")
            
            if 'io_percentage' in self.df.columns and 'compute_percentage' in self.df.columns:
                avg_io = self.df["io_percentage"].fillna(0).mean()
                avg_compute = self.df["compute_percentage"].fillna(0).mean()
                report.append(f"Average IO Time: {avg_io:.2f}%")
                report.append(f"Average Compute Time: {avg_compute:.2f}%")
            
            # 各阶段平均占比
            report.append("\n" + "-" * 60)
            report.append("PHASE DATA STATUS:")
            report.append("-" * 60)
            
            phase_cols = [col for col in self.df.columns if col.endswith('_percentage') 
                         and col not in ['io_percentage', 'compute_percentage']]
            
            if phase_cols:
                report.append(f"Found {len(phase_cols)} phase columns")
                report.append("\nAverage Phase Distribution:")
                for col in phase_cols[:10]:  # 只显示前10个
                    if col in self.df.columns:
                        phase_name = col.replace('_percentage', '').replace('_', ' ').title()
                        avg_percent = self.df[col].fillna(0).mean()
                        if avg_percent > 0:
                            report.append(f"  {phase_name:30s}: {avg_percent:6.2f}%")
                if len(phase_cols) > 10:
                    report.append(f"  ... and {len(phase_cols) - 10} more phases")
            else:
                report.append("WARNING: No phase data found in logs!")
                report.append("The log file contains total epoch times but no breakdown by phase.")
                report.append("This is likely because the TrainingTimeLogger is not correctly")
                report.append("recording phase durations.")
            
            # 按epoch的详细数据
            report.append("\n" + "-" * 60)
            report.append("DETAILED EPOCH DATA:")
            report.append("-" * 60)
            
            for idx, row in self.df.iterrows():
                report.append(f"\nEpoch {int(row.get('epoch', idx))}:")
                if 'total_time' in row:
                    report.append(f"  Total Time: {row['total_time']:.2f}s")
                if 'io_percentage' in row and 'compute_percentage' in row:
                    report.append(f"  IO Time: {row['io_percentage']:.1f}%")
                    report.append(f"  Compute Time: {row['compute_percentage']:.1f}%")
        else:
            report.append("\nNo data available in log file.")
        
        # 添加问题诊断
        report.append("\n" + "-" * 60)
        report.append("DIAGNOSTIC INFORMATION:")
        report.append("-" * 60)
        report.append("Issue: All phase percentages are 0.0%")
        report.append("Possible causes:")
        report.append("1. TrainingTimeLogger is not recording phase durations")
        report.append("2. Phase timings are not being calculated correctly")
        report.append("3. Log file structure is incorrect")
        report.append("\nRecommended fix:")
        report.append("Check that in your training code, you are calling:")
        report.append("  time_logger.start_phase('phase_name')")
        report.append("  time_logger.end_phase('phase_name')")
        report.append("for each phase, and that record_epoch_end() is called")
        report.append("after each epoch to calculate percentages.")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Report saved to {save_path}")
        
        print(report_text)
        return report_text

    
    def plot_epoch_time_comparison(self, save_path=None):
        """绘制每个epoch的IO vs Compute时间对比 - 修复版"""
        
        if len(self.df) == 0:
            print("没有足够的数据进行可视化")
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 设置专业的数据可视化颜色方案
        # 使用Set3调色板，但重新排序以确保主要阶段有更好的颜色
        n_colors = 12  # Set3调色板有12种颜色
        base_colors = plt.cm.Set3(np.linspace(0, 1, n_colors))
        
        # 为特定阶段定义专用颜色
        phase_specific_colors = {
            'ray_dataset_execution': '#3B7B9A',  # 深蓝色 - 主要IO阶段
            'batch_data_processing': '#6DAEDB',   # 中蓝色 - 数据处理
            'data_transfer_to_gpu': '#88C1E9',    # 浅蓝色 - GPU传输
            'model_forward_pass': '#D99E82',      # 橙色 - 前向传播
            'backward_pass': '#F2B988',           # 浅橙色 - 反向传播
            'optimizer_step': '#F5D0A9',          # 淡橙色 - 优化器步骤
            'cleanup_and_sync': '#D9D9D9',        # 灰色 - 清理同步
            'graph_data_preparation': '#A6DBA0',  # 绿色 - 图数据准备
            'dataset_iterator_creation': '#C2E0C6' # 浅绿色 - 迭代器创建
        }
        
        # 1. 总时间趋势
        ax = axes[0, 0]
        if "epoch" in self.df.columns and "total_time" in self.df.columns:
            ax.plot(self.df["epoch"], self.df["total_time"], 'o-', linewidth=2, markersize=8, color='#3B7B9A')
            ax.set_xlabel("Epoch", fontsize=11)
            ax.set_ylabel("Total Time (seconds)", fontsize=11)
            ax.set_title("Total Training Time per Epoch", fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # 添加数值标签
            for i, (epoch, time_val) in enumerate(zip(self.df["epoch"], self.df["total_time"])):
                if i % 2 == 0:  # 每隔一个epoch显示一次，避免重叠
                    ax.text(epoch, time_val, f'{time_val:.1f}s', 
                        ha='center', va='bottom', fontsize=8)
        else:
            ax.text(0.5, 0.5, "No epoch/time data", 
                ha='center', va='center', transform=ax.transAxes)
            ax.set_title("Total Training Time", fontsize=12, fontweight='bold')
        
        # 2. IO vs Compute 堆叠面积图（如果有数据）
        ax = axes[0, 1]
        if "io_percentage" in self.df.columns and "compute_percentage" in self.df.columns:
            epochs = self.df["epoch"]
            io_percent = self.df["io_percentage"].fillna(0)
            compute_percent = self.df["compute_percentage"].fillna(0)
            
            # 检查是否有有效数据
            if io_percent.sum() > 0 or compute_percent.sum() > 0:
                ax.fill_between(epochs, 0, io_percent, alpha=0.8, label="IO Time", color='#3B7B9A')
                ax.fill_between(epochs, io_percent, 100, alpha=0.8, label="Compute Time", color='#D99E82')
                ax.set_xlabel("Epoch", fontsize=11)
                ax.set_ylabel("Time Percentage (%)", fontsize=11)
                ax.set_title("IO vs Compute Time Distribution", fontsize=12, fontweight='bold')
                ax.legend(loc='upper right', fontsize=10)
                ax.grid(True, alpha=0.3)
                ax.set_ylim(0, 100)
            else:
                ax.text(0.5, 0.5, "No IO/Compute data available", 
                    ha='center', va='center', transform=ax.transAxes)
                ax.set_title("IO vs Compute Time Distribution", fontsize=12, fontweight='bold')
        else:
            ax.text(0.5, 0.5, "No phase data", 
                ha='center', va='center', transform=ax.transAxes)
            ax.set_title("IO vs Compute Time", fontsize=12, fontweight='bold')
        
        # 3. 每个epoch的阶段构成堆叠柱状图
        ax = axes[1, 0]
        
        # 收集所有阶段百分比列
        phase_percentage_cols = [col for col in self.df.columns if col.endswith('_percentage') 
                            and col not in ['io_percentage', 'compute_percentage']]
        
        if phase_percentage_cols:
            # 简化阶段名称，去掉epoch编号前缀
            def simplify_phase_name(phase_col):
                # 去掉 _percentage 后缀
                name = phase_col.replace('_percentage', '')
                # 去掉 epoch_X_ 前缀
                if name.startswith('epoch_'):
                    # 找到第三个下划线的位置
                    parts = name.split('_')
                    if len(parts) >= 3 and parts[2].isdigit():
                        # 格式: epoch_X_Y_phase_name
                        return '_'.join(parts[3:])
                    elif len(parts) >= 2:
                        # 格式: epoch_X_phase_name
                        return '_'.join(parts[2:])
                return name
            
            # 创建阶段名称到颜色的映射
            simplified_names = [simplify_phase_name(col) for col in phase_percentage_cols]
            unique_names = list(set(simplified_names))
            
            # 为每个阶段分配颜色，优先使用专用颜色
            phase_colors = {}
            for i, name in enumerate(unique_names):
                if name in phase_specific_colors:
                    phase_colors[name] = phase_specific_colors[name]
                else:
                    # 使用Set3调色板的颜色，但跳过已使用的专用颜色
                    color_idx = i % n_colors
                    phase_colors[name] = base_colors[color_idx]
            
            # 准备堆叠数据
            epochs_list = self.df["epoch"].tolist()
            bottom = np.zeros(len(self.df))
            
            # 按阶段名称分组，将相同简化名称的阶段合并
            phase_groups = {}
            for col, simple_name in zip(phase_percentage_cols, simplified_names):
                if simple_name not in phase_groups:
                    phase_groups[simple_name] = []
                phase_groups[simple_name].append(col)
            
            # 按阶段的重要性（平均占比）排序，确保主要阶段在底部
            phase_avg_percentage = {}
            for phase_name, cols in phase_groups.items():
                if len(cols) == 1:
                    avg_percent = self.df[cols[0]].fillna(0).mean()
                else:
                    avg_percent = self.df[cols].fillna(0).sum(axis=1).mean()
                phase_avg_percentage[phase_name] = avg_percent
            
            # 按平均占比从高到低排序
            sorted_phases = sorted(phase_groups.items(), key=lambda x: phase_avg_percentage[x[0]], reverse=True)
            
            # 绘制堆叠柱状图
            bars = []
            labels = []
            for phase_name, cols in sorted_phases:
                # 计算每个epoch中该阶段的总百分比
                if len(cols) == 1:
                    phase_data = self.df[cols[0]].fillna(0)
                else:
                    # 合并多个列（如果同一个阶段有多个实例）
                    phase_data = self.df[cols].fillna(0).sum(axis=1)
                
                bars.append(ax.bar(epochs_list, phase_data, bottom=bottom, 
                                color=phase_colors[phase_name], label=phase_name,
                                edgecolor='white', linewidth=0.5))
                bottom += phase_data.values
                labels.append(phase_name)
            
            ax.set_xlabel("Epoch", fontsize=11)
            ax.set_ylabel("Time Percentage (%)", fontsize=11)
            ax.set_title("Phase Breakdown by Epoch (Stacked)", fontsize=12, fontweight='bold')
            ax.set_xticks(epochs_list)
            ax.set_xticklabels([f"E{int(e)}" for e in epochs_list], rotation=45, fontsize=10)
            ax.grid(True, alpha=0.3, axis='y')
            ax.set_ylim(0, 100)
            
            # 添加图例 - 限制图例项数量，避免过于拥挤
            max_legend_items = 8
            if len(labels) > max_legend_items:
                # 只显示最重要的阶段
                important_labels = labels[:max_legend_items]
                important_labels.append("Others")
                
                # 重新绘制图例
                ax.legend(important_labels, title="Phases", bbox_to_anchor=(1.05, 1), 
                        loc='upper left', fontsize=9, title_fontsize=10)
            else:
                ax.legend(labels, title="Phases", bbox_to_anchor=(1.05, 1), 
                        loc='upper left', fontsize=9, title_fontsize=10)
            
        else:
            ax.text(0.5, 0.5, "No phase data available", 
                ha='center', va='center', transform=ax.transAxes)
            ax.set_title("Phase Breakdown by Epoch", fontsize=12, fontweight='bold')
        
        # 4. 平均占比饼图 - 修复版
        ax = axes[1, 1]
        
        # 计算平均IO和Compute时间
        if "io_percentage" in self.df.columns and "compute_percentage" in self.df.columns:
            avg_io = self.df["io_percentage"].fillna(0).mean()
            avg_compute = self.df["compute_percentage"].fillna(0).mean()
            
            # 处理可能的NaN值
            if np.isnan(avg_io):
                avg_io = 0
            if np.isnan(avg_compute):
                avg_compute = 0
            
            # 确保数值有效
            if avg_io + avg_compute > 0:
                # 创建数据
                sizes = [avg_io, avg_compute]
                labels_pie = ['IO Time', 'Compute Time']
                colors_pie = ['#3B7B9A', '#D99E82']  # 使用与面积图一致的颜色
                
                # 过滤掉大小为0的切片
                filtered_sizes = []
                filtered_labels = []
                filtered_colors = []
                
                for i, (size, label, color) in enumerate(zip(sizes, labels_pie, colors_pie)):
                    if size > 0:
                        filtered_sizes.append(size)
                        filtered_labels.append(label)
                        filtered_colors.append(color)
                
                if filtered_sizes:
                    wedges, texts, autotexts = ax.pie(
                        filtered_sizes,
                        labels=filtered_labels,
                        autopct='%1.1f%%',
                        colors=filtered_colors,
                        startangle=90,
                        textprops={'fontsize': 10}
                    )
                    # 美化百分比文本
                    for autotext in autotexts:
                        autotext.set_color('white')
                        autotext.set_fontweight('bold')
                    
                    ax.set_title(f"Average Time Distribution\nIO: {avg_io:.1f}%, Compute: {avg_compute:.1f}%", 
                            fontsize=12, fontweight='bold')
                else:
                    ax.text(0.5, 0.5, "No time distribution data", 
                        ha='center', va='center', transform=ax.transAxes)
                    ax.set_title("Average Time Distribution", fontsize=12, fontweight='bold')
            else:
                ax.text(0.5, 0.5, "All times are 0%", 
                    ha='center', va='center', transform=ax.transAxes)
                ax.set_title("Average Time Distribution", fontsize=12, fontweight='bold')
        else:
            ax.text(0.5, 0.5, "No IO/Compute data", 
                ha='center', va='center', transform=ax.transAxes)
            ax.set_title("Average Time Distribution", fontsize=12, fontweight='bold')
        
        # 设置总标题
        if self.data and "model_name" in self.data[0]:
            model_name = self.data[0].get("model_name", "Unknown Model")
        else:
            model_name = "Unknown Model"
        
        plt.suptitle(f"Training Time Analysis: {model_name}", 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            try:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"图表已保存到: {save_path}")
            except Exception as e:
                print(f"保存图表时出错: {e}")
        return fig

def plot_detailed_phase_breakdown(self, save_path=None, top_n=10):
    """绘制详细的阶段构成图 - 可选显示前N个最重要的阶段"""
    
    if len(self.df) == 0:
        print("没有足够的数据进行可视化")
        return None
    
    # 收集所有阶段百分比列
    phase_percentage_cols = [col for col in self.df.columns if col.endswith('_percentage') 
                           and col not in ['io_percentage', 'compute_percentage']]
    
    if not phase_percentage_cols:
        print("没有阶段数据")
        return None
    
    # 创建图形
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # 1. 堆叠柱状图（所有阶段）
    ax1 = axes[0]
    
    # 简化阶段名称
    def simplify_phase_name(phase_col):
        name = phase_col.replace('_percentage', '')
        if name.startswith('epoch_'):
            parts = name.split('_')
            if len(parts) >= 3 and parts[2].isdigit():
                return '_'.join(parts[3:])
            elif len(parts) >= 2:
                return '_'.join(parts[2:])
        return name
    
    # 准备堆叠数据
    epochs_list = self.df["epoch"].tolist()
    simplified_names = [simplify_phase_name(col) for col in phase_percentage_cols]
    
    # 按阶段名称分组并合并
    phase_groups = {}
    for col, simple_name in zip(phase_percentage_cols, simplified_names):
        if simple_name not in phase_groups:
            phase_groups[simple_name] = []
        phase_groups[simple_name].append(col)
    
    # 为每个阶段分配颜色
    color_palette = plt.cm.Set3(np.linspace(0, 1, len(phase_groups)))
    phase_colors = {}
    for i, phase_name in enumerate(phase_groups.keys()):
        phase_colors[phase_name] = color_palette[i % len(color_palette)]
    
    # 绘制堆叠柱状图
    bottom = np.zeros(len(self.df))
    bars = []
    labels = []
    
    for phase_name, cols in phase_groups.items():
        # 计算每个epoch中该阶段的总百分比
        if len(cols) == 1:
            phase_data = self.df[cols[0]].fillna(0)
        else:
            phase_data = self.df[cols].fillna(0).sum(axis=1)
        
        bars.append(ax1.bar(epochs_list, phase_data, bottom=bottom, 
                           color=phase_colors[phase_name], label=phase_name))
        bottom += phase_data.values
        labels.append(phase_name)
    
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Time Percentage (%)")
    ax1.set_title("Phase Breakdown by Epoch (Stacked)")
    ax1.set_xticks(epochs_list)
    ax1.set_xticklabels([f"E{int(e)}" for e in epochs_list], rotation=45)
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim(0, 100)
    
    # 将图例放在图表右侧
    ax1.legend(labels, title="Phases", bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # 2. 阶段重要性水平柱状图（平均占比）
    ax2 = axes[1]
    
    # 计算每个阶段的平均占比
    phase_avg_percentage = {}
    for phase_name, cols in phase_groups.items():
        if len(cols) == 1:
            avg_percent = self.df[cols[0]].fillna(0).mean()
        else:
            avg_percent = self.df[cols].fillna(0).sum(axis=1).mean()
        phase_avg_percentage[phase_name] = avg_percent
    
    # 按平均占比排序
    sorted_phases = sorted(phase_avg_percentage.items(), key=lambda x: x[1], reverse=True)
    
    # 选择前N个阶段
    if top_n > 0 and top_n < len(sorted_phases):
        top_phases = sorted_phases[:top_n]
        other_percent = sum(percent for _, percent in sorted_phases[top_n:])
        if other_percent > 0:
            top_phases.append(("Other", other_percent))
    else:
        top_phases = sorted_phases
    
    # 提取阶段名称和占比
    phase_names = [name for name, _ in top_phases]
    avg_percentages = [percent for _, percent in top_phases]
    
    # 绘制水平柱状图
    y_pos = np.arange(len(phase_names))
    bars2 = ax2.barh(y_pos, avg_percentages, 
                     color=[phase_colors.get(name, 'gray') for name in phase_names])
    
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(phase_names)
    ax2.set_xlabel('Average Percentage (%)')
    ax2.set_title(f'Top {len(phase_names)} Phase Distribution')
    ax2.set_xlim(0, max(avg_percentages) * 1.2)
    
    # 添加数值标签
    for bar, val in zip(bars2, avg_percentages):
        ax2.text(val, bar.get_y() + bar.get_height()/2, 
                f'{val:.1f}%', va='center', ha='left', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        try:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"详细阶段构成图已保存到: {save_path}")
        except Exception as e:
            print(f"保存图表时出错: {e}")
    
    return fig
    


def analyze_latest_log():
    """分析最新的日志文件 - 修复版"""
    
    # 查找最新的日志文件
    log_dir = Path("./training_logs")
    if not log_dir.exists():
        # 尝试其他可能的位置
        log_dir = Path("training_time_logs")
        if not log_dir.exists():
            print(f"Log directory not found: {log_dir}")
            return None
    
    json_files = list(log_dir.glob("*_time_log.json"))
    
    if not json_files:
        print("No log files found!")
        return None
    
    # 使用最新的日志文件
    latest_log = max(json_files, key=lambda x: x.stat().st_mtime)
    print(f"Analyzing latest log file: {latest_log}")
    
    # 创建可视化器
    visualizer = TrainingTimeVisualizer(latest_log)
    
    # 生成报告
    report_file = latest_log.parent / f"{latest_log.stem}_report.txt"
    visualizer.create_detailed_report(report_file)
    
    # 首先绘制简单图表确保不崩溃
    simple_plot_file = latest_log.parent / f"{latest_log.stem}_simple.png"
    visualizer.plot_simple_time_chart(simple_plot_file)
    
    # 然后尝试绘制完整图表
    try:
        plot_file = latest_log.parent / f"{latest_log.stem}_plots.png"
        visualizer.plot_epoch_time_comparison(plot_file)
    except Exception as e:
        print(f"绘制完整图表时出错: {e}")
        print("已生成简单图表作为替代")
    
    return visualizer


if __name__ == "__main__":
    # 直接运行此文件可以分析最新的日志
    print("=" * 60)
    print("Training Time Log Analyzer")
    print("=" * 60)
    
    visualizer = analyze_latest_log()
    
    if visualizer is not None:
        print("\n分析完成!")