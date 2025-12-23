import time
import psutil
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from collections import defaultdict

class EnhancedTrainingProfiler:
    """增强版训练性能分析器 - 修复统计逻辑版"""
    
    def __init__(self, output_dir="profiler_output"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 阶段分类
        self.io_phase_keywords = ["data", "io", "load", "read", "write", 
                                 "transfer", "preprocess", "dataset", "batch"]
        self.compute_phase_keywords = ["forward", "backward", "compute", 
                                       "model", "optimizer", "graph"]
        self.reset()
    
    def reset(self):
        self.timers = defaultdict(list)
        self.nested_phases = defaultdict(list) # Parent -> [Children]
        self.phase_stack = []
        self.phase_start_times = {}
        self.io_stats = defaultdict(lambda: defaultdict(float))
        self.memory_usage = []
        self.epoch_count = 0
        self.pipeline_timeline = [] # Flat list of all events
        self.bubble_time = 0
        
    def start_phase(self, phase_name):
        start_time = time.perf_counter()
        
        if self.phase_stack:
            parent = self.phase_stack[-1]
            if phase_name not in self.nested_phases[parent]:
                self.nested_phases[parent].append(phase_name)
        
        if phase_name in self.phase_start_times:
            # 避免递归调用同一名称导致覆盖
            pass 
            
        self.phase_stack.append(phase_name)
        self.phase_start_times[phase_name] = start_time
        
        # Epoch 计数逻辑
        if phase_name.startswith("whole_epoch_"):
            self.epoch_count += 1

    def end_phase(self, phase_name):
        if phase_name not in self.phase_start_times:
            return
        
        # LIFO 检查
        if self.phase_stack and self.phase_stack[-1] == phase_name:
            self.phase_stack.pop()
        else:
            if phase_name in self.phase_stack:
                self.phase_stack.remove(phase_name)
        
        end_time = time.perf_counter()
        start_time = self.phase_start_times[phase_name]
        elapsed_time = end_time - start_time
        
        self.timers[phase_name].append(elapsed_time)
        del self.phase_start_times[phase_name]

        current_event = {
            'phase': phase_name,
            'start': start_time,
            'end': end_time,
            'duration': elapsed_time,
            'type': self._get_phase_type(phase_name),
            'is_io': self._is_io_intensive(phase_name)
        }
        
        # === 修复点 1: 正确处理时间线和气泡 ===
        # 先添加到列表
        self.pipeline_timeline.append(current_event)
        
        # 只有当不是嵌套在其他事件内部（或者是顶层事件）时，才检测气泡
        # 或者更简单：只在同一层级检测，但这里我们简单地基于时间流检测
        self._detect_bubble_time_fixed(current_event)

        # 记录 IO 统计 (略，保持原样)
        if self._is_io_intensive(phase_name):
            self._record_io_stats(phase_name, elapsed_time)

    def _detect_bubble_time_fixed(self, current_event):
        """修复后的气泡检测逻辑"""
        # 如果时间线只有当前这一个事件，无法计算
        if len(self.pipeline_timeline) < 2:
            return

        # 获取上一个事件。注意：由于嵌套，上一个 append 的可能是子事件。
        # 我们需要找到在时间上紧邻当前事件开始之前的那个结束点。
        # 这里简化逻辑：比较 timeline 中倒数第二个事件（last_recorded_event）
        
        # 注意：pipeline_timeline 此时包含 [..., last_event, current_event]
        last_event = self.pipeline_timeline[-2]
        
        # 如果上一个事件是“气泡”，我们需要再往前找一个实体事件吗？
        # 不需要，因为插入逻辑保证了气泡在实体事件之间。
        
        current_start = current_event['start']
        last_end = last_event['end']
        
        # 只有当当前事件开始时间 明显晚于 上一个事件结束时间
        # 并且，这通常只适用于非嵌套关系的事件流。
        # 如果 current 是 parent，last 是 child，current_start (早) < last_end (晚)，不会触发。
        # 如果 current 是 child2，last 是 child1，则可能触发。
        
        if current_start > last_end + 0.0001: # 加一点容差
            bubble_duration = current_start - last_end
            self.bubble_time += bubble_duration
            
            bubble_event = {
                'phase': 'bubble',
                'start': last_end,
                'end': current_start,
                'duration': bubble_duration,
                'type': 'bubble',
                'is_io': False
            }
            
            # === 关键修复 ===
            # 将气泡插入到 current_event 之前！
            # 现在的 list 是 [..., last, current]
            # 我们要变成 [..., last, bubble, current]
            # 这样下一次 current 变成 last 时，时间是连续的。
            self.pipeline_timeline.insert(-1, bubble_event)

    def _get_phase_type(self, phase_name):
        # (保持原有逻辑)
        if 'experiment_dataset_preparation' in phase_name: return 'data_preparation'
        if 'experiment_training_phase' in phase_name: return 'training_phase'
        if 'whole_epoch' in phase_name: return 'epoch'
        if any(k in phase_name.lower() for k in self.io_phase_keywords): return 'io'
        if any(k in phase_name.lower() for k in self.compute_phase_keywords): return 'compute'
        return 'other'

    def _is_io_intensive(self, phase_name):
        return any(k in phase_name.lower() for k in self.io_phase_keywords)
        
    def _record_io_stats(self, phase_name, elapsed_time):
        # (保持原有逻辑，略)
        pass

    def print_enhanced_report(self, pipeline_depth=2):
        """打印报告"""
        summary = self.get_summary(pipeline_depth=pipeline_depth)
        
        print("\n" + "="*80)
        print("增强版训练性能分析报告 ")
        print("="*80)
        
        print(f"总持续时间: {summary['total_duration']:.2f}秒")
        print(f"有效工作时间 (IO+计算): {summary['io_vs_compute']['total_work_time']:.2f}秒")
        
        d_impact = summary['data_preparation_impact']
        training_time_net = summary['total_duration'] - d_impact['data_prep_time']
        print(f"数据准备时间: {d_impact['data_prep_time']:.2f}秒")
        print(f"净训练时间: {training_time_net:.2f}秒")
        
        eff = summary['pipeline_efficiency']
        print(f"\n流水线效率 (L={pipeline_depth}):")
        print(f"气泡时间: {eff['bubble_time']:.2f}秒")
        print(f"理想时间: {eff['ideal_pipeline_time']:.2f}秒")
        print(f"效率: {eff['pipeline_efficiency_percentage']:.2f}%")
        
        # 自动调用绘图，并传递相同的 depth 参数，解决问题(3)
        self.plot_pipeline_analysis(pipeline_depth=pipeline_depth, save_path="pipeline_analysis_fixed.png")

    
    def get_summary(self, pipeline_depth=3):
        """
        获取摘要 - 最终修复版 (键名兼容 + 准确Batch统计)
        """
        summary = {}
        
        # 1. 基础统计
        phase_summary = {}
        for phase_name, times in self.timers.items():
            if times:
                phase_summary[phase_name] = {
                    'total_time': sum(times), 'mean_time': np.mean(times),
                    'count': len(times), 'max_time': max(times),
                    'type': self._get_phase_type(phase_name),
                    'is_io': self._is_io_intensive(phase_name)
                }
        summary['phases'] = phase_summary

        # 2. 数据集准备 (Phase 1)
        prep_time = 0.0
        if 'experiment_dataset_preparation' in phase_summary:
            prep_time = phase_summary['experiment_dataset_preparation']['total_time']
        elif 'netcdf_data_loading' in phase_summary:
            prep_time = phase_summary['netcdf_data_loading']['total_time']
        summary['dataset_preparation_time'] = prep_time

        # 3. 训练循环分解 (Phase 2) & 寻找瓶颈
        train_io_time = 0
        train_compute_time = 0
        parent_phases = set(self.nested_phases.keys())
        
        max_batch_latency = 0
        
        for phase_name, stats in phase_summary.items():
            # 排除 Phase 1 和父容器
            if 'experiment_dataset' in phase_name or 'netcdf' in phase_name: continue
            if phase_name in parent_phases or 'whole_epoch' in phase_name or 'experiment_training' in phase_name: continue
            if phase_name == 'bubble': continue

            if stats['is_io']:
                train_io_time += stats['total_time']
            else:
                train_compute_time += stats['total_time']
            
            # 寻找流水线瓶颈 (max mean time of step)
            # 只要是 batch 相关的操作，或者是 forward/backward/ray_dataset
            if 'batch' in phase_name or 'ray_dataset' in phase_name or 'forward' in phase_name:
                max_batch_latency = max(max_batch_latency, stats['mean_time'])

        summary['training_breakdown'] = {
            'io': train_io_time, 'compute': train_compute_time,
            'total': train_io_time + train_compute_time
        }
        
        # 4. IO vs Compute 全局
        global_io = prep_time + train_io_time
        global_work = global_io + train_compute_time
        summary['io_vs_compute'] = {
            'io_time': global_io, 'compute_time': train_compute_time, 'total_work_time': global_work
        }

        # 5. 总耗时
        if self.pipeline_timeline:
            start_t = min(e['start'] for e in self.pipeline_timeline)
            end_t = max(e['end'] for e in self.pipeline_timeline)
            total_duration = end_t - start_t
        else:
            total_duration = 0
        summary['total_duration'] = total_duration
        
        # 6. 精确计算 Batch 数 (采用您的建议)
        total_batches = 0
        for phase_name, stats in phase_summary.items():
            if 'batch' in phase_name.lower():
                total_batches = max(total_batches, stats['count'])
        
        if total_batches == 0:
            total_batches = max(self.epoch_count * 1, 1) # Fallback

        # 7. 流水线效率计算
        # 公式: (L + N - 1) * T_bottleneck
        ideal_time = (pipeline_depth + total_batches - 1) * max_batch_latency
        
        efficiency_val = (ideal_time / total_duration * 100) if total_duration > 0 else 0

        summary['pipeline_efficiency'] = {
            'bubble_time': self.bubble_time,
            'ideal_pipeline_time': ideal_time,
            'actual_pipeline_time': total_duration,
            # === 修复点: 使用您代码需要的键名 ===
            'pipeline_efficiency_percentage': efficiency_val, 
            'bottleneck_time': max_batch_latency
        }

        # 8. 补全旧键名以兼容 print_enhanced_report
        summary['data_preparation_impact'] = {
            'data_prep_time': prep_time,
            'data_prep_percentage': (prep_time / total_duration * 100) if total_duration > 0 else 0,
            'avg_epoch_time': total_duration / max(self.epoch_count, 1)
        }
        
        summary['pipeline_depth_used'] = pipeline_depth
        summary['epochs'] = {'total_epochs': self.epoch_count, 'total_batches': total_batches}
        
        return summary

    def plot_pipeline_analysis(self, save_path=None, pipeline_depth=3):
        """
        绘制 2x2 综合分析图表 (同步更新键名引用)
        """
        fig = plt.figure(figsize=(20, 14))
        fig.patch.set_facecolor('#F5F5F5')
        
        summary = self.get_summary(pipeline_depth=pipeline_depth)
        
        # 图 1: Pie
        ax1 = plt.subplot(2, 2, 1)
        io_t = summary['io_vs_compute']['io_time']
        comp_t = summary['io_vs_compute']['compute_time']
        wedges, texts, autotexts = ax1.pie([io_t, comp_t], autopct='%1.1f%%', startangle=45, 
                                          colors=['#FF7043', '#26A69A'], explode=(0, 0.1), shadow=True,
                                          textprops={'fontsize': 11, 'weight': 'bold'})
        ax1.legend(wedges, ['Total IO Overhead\n(Data Prep + Ray)', 'Effective Compute\n(GPU)'], loc="lower left")
        ax1.set_title('Global Resource Usage: IO vs Compute', fontsize=14, fontweight='bold')

        # 图 2: Stacked Bar
        ax2 = plt.subplot(2, 2, 2)
        prep = summary['dataset_preparation_time']
        tr_io = summary['training_breakdown']['io']
        tr_cp = summary['training_breakdown']['compute']
        ax2.bar(['Phase 1:\nDataset Prep'], [prep], color='#78909C', edgecolor='black', width=0.5, label='Metadata/Prep (CPU)')
        ax2.bar(['Phase 2:\nModel Training'], [tr_cp], color='#26A69A', edgecolor='black', width=0.5, label='Compute (GPU)')
        ax2.bar(['Phase 2:\nModel Training'], [tr_io], bottom=[tr_cp], color='#FFAB91', edgecolor='black', width=0.5, label='Training IO (Ray)', hatch='//')
        ax2.set_ylabel('Time (seconds)')
        ax2.set_title('Phase Breakdown: Where is the time going?', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)

        # 图 3: Pipeline Efficiency (同步更新键名)
        ax3 = plt.subplot(2, 2, 3)
        eff_data = summary['pipeline_efficiency']
        ideal = eff_data['ideal_pipeline_time']
        actual = eff_data['actual_pipeline_time']
        bottleneck = eff_data['bottleneck_time']
        # 使用修复后的键名
        eff_pct = eff_data['pipeline_efficiency_percentage'] 
        
        bars = ax3.bar(['Ideal Pipeline', 'Actual Execution'], [ideal, actual], 
                      color=['#42A5F5', '#EF5350'], width=0.6, edgecolor='black')
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2, height, f'{height:.1f}s', ha='center', va='bottom', fontweight='bold')
        
        efficiency_text = (
            f"Pipeline Efficiency: {eff_pct:.1f}%\n"
            f"Bottleneck Step: {bottleneck:.2f}s\n"
            f"(Ideal = Bottleneck * Batches)"
        )
        ax3.text(0.5, 0.8, efficiency_text, transform=ax3.transAxes, ha='center', 
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))
        ax3.set_ylabel('Total Duration (seconds)')
        ax3.set_title('Pipeline Efficiency Gap\n(Massive Latency due to Blocking IO)', fontsize=14, fontweight='bold')
        ax3.grid(axis='y', alpha=0.3)

        # 图 4: Gantt
        ax4 = plt.subplot(2, 2, 4)
        whitelist = ['ray_dataset', 'data_transfer', 'forward', 'backward', 'optimizer']
        color_map = {'ray_dataset': '#D32F2F', 'data_transfer': '#FBC02D', 'forward': '#1976D2', 'backward': '#64B5F6', 'optimizer': '#0097A7'}
        
        if self.pipeline_timeline:
            events = [e for e in self.pipeline_timeline if any(k in e['phase'].lower() for k in whitelist)]
            events.sort(key=lambda x: x['start'])
            if events:
                start_offset = events[0]['start']
                for e in events:
                    start = e['start'] - start_offset
                    duration = e['duration']
                    phase = e['phase'].lower()
                    is_gpu = any(x in phase for x in ['forward', 'backward', 'optimizer'])
                    is_transfer = 'transfer' in phase
                    
                    if is_gpu:
                        y = 1
                        color = color_map.get('forward') if 'forward' in phase else (color_map.get('backward') if 'backward' in phase else color_map.get('optimizer'))
                    elif is_transfer:
                        y = 0.5
                        color = color_map['data_transfer']
                    else:
                        y = 0
                        color = color_map['ray_dataset']
                    
                    ax4.barh(y, duration, left=start, height=0.4, color=color, edgecolor='none')
                
                ax4.set_yticks([0, 0.5, 1])
                ax4.set_yticklabels(['CPU/IO (Ray)\n(Blocking)', 'Transfer', 'GPU Compute\n(Starved)'], fontweight='bold')
                ax4.set_xlabel('Timeline (seconds)')
                ax4.set_title('Training Timeline (Micro-View)\nRed = Blocking IO, Blue = Effective Compute', fontsize=14, fontweight='bold')
                ax4.grid(axis='x', which='both', alpha=0.3)
                ax4.text(0.5, -0.25, "Note: The empty white space between Blue blocks is GPU Idle Time", 
                        transform=ax4.transAxes, ha='center', color='#D32F2F', fontweight='bold')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Chart saved to: {save_path}")