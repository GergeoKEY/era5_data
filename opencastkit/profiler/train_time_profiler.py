# enhanced_time_logger.py
import json
import time
import pandas as pd
from datetime import datetime
from pathlib import Path
from collections import defaultdict

class TrainingTimeLogger:
    """增强版训练时间记录器 - 修复阶段记录问题"""
    
    def __init__(self, log_dir="training_logs", experiment_name=None):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        if experiment_name:
            self.experiment_name = experiment_name
        else:
            self.experiment_name = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.log_file = self.log_dir / f"{self.experiment_name}_time_log.json"
        
        # 存储每个阶段的计时数据
        self.phase_data = defaultdict(list)  # {phase_name: [(start_time, end_time), ...]}
        self.current_epoch = None
        self.epoch_start_time = None
        
        print(f"时间日志将保存到: {self.log_file}")
    
    def start_phase(self, phase_name):
        """开始记录一个阶段的用时"""
        start_time = time.time()
        self.phase_data[phase_name].append({
            "start": start_time,
            "end": None,  # 会在 end_phase 中填充
            "duration": None
        })
        print(f"DEBUG: 开始阶段 '{phase_name}'，这是该阶段第 {len(self.phase_data[phase_name])} 次调用")
    
    def end_phase(self, phase_name):
        """结束一个阶段的记录"""
        if phase_name not in self.phase_data or not self.phase_data[phase_name]:
            print(f"警告: 尝试结束未开始的阶段 '{phase_name}'")
            return
        
        # 获取该阶段最近的一次开始记录
        phase_record = self.phase_data[phase_name][-1]
        
        # 确保这个阶段还没有结束
        if phase_record["end"] is not None:
            print(f"警告: 阶段 '{phase_name}' 已经结束过")
            return
        
        end_time = time.time()
        phase_record["end"] = end_time
        phase_record["duration"] = end_time - phase_record["start"]
        
        print(f"DEBUG: 结束阶段 '{phase_name}'，用时 {phase_record['duration']:.3f}秒")
    
    def record_epoch_start(self, epoch, total_epochs, batch_size, lr, model_name):
        """记录一个epoch的开始"""
        # 重置阶段数据
        self.phase_data.clear()
        self.current_epoch = {
            "epoch": epoch,
            "total_epochs": total_epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "model_name": model_name,
            "start_time": time.time(),
            "phases": {}
        }
        self.epoch_start_time = time.time()
        print(f"DEBUG: 开始记录 Epoch {epoch}，清空阶段数据")
    
    def record_epoch_end(self):
        """记录一个epoch的结束，保存到日志文件"""
        if self.current_epoch is None:
            print("警告: 没有当前epoch数据")
            return None
        
        # 计算总时间
        total_time = time.time() - self.epoch_start_time
        self.current_epoch["total_time"] = total_time
        
        # 汇总阶段数据
        for phase_name, phase_records in self.phase_data.items():
            if phase_records:
                # 计算该阶段的总时间
                total_duration = 0
                for record in phase_records:
                    if record["duration"] is not None:
                        total_duration += record["duration"]
                
                if total_duration > 0:
                    # 计算百分比
                    percentage = (total_duration / total_time * 100) if total_time > 0 else 0
                    
                    # 存储到当前epoch数据
                    self.current_epoch["phases"][phase_name] = {
                        "duration": total_duration,
                        "percentage": percentage,
                        "count": len(phase_records)  # 记录该阶段被调用了多少次
                    }
        
        # 读取现有日志
        log_data = []
        if self.log_file.exists():
            try:
                with open(self.log_file, 'r') as f:
                    log_data = json.load(f)
            except:
                log_data = []
        
        # 添加新数据
        log_data.append(self.current_epoch)
        
        # 保存到文件
        with open(self.log_file, 'w') as f:
            json.dump(log_data, f, indent=2)
        
        # 也保存CSV格式
        self._save_csv(log_data)
        
        print(f"DEBUG: Epoch {self.current_epoch['epoch']} 完成，总时间: {total_time:.2f}秒")
        print(f"DEBUG: 记录了 {len(self.current_epoch['phases'])} 个阶段:")
        for phase, data in self.current_epoch["phases"].items():
            print(f"  - {phase}: {data['duration']:.2f}秒 ({data['percentage']:.1f}%) [{data['count']}次]")
        
        epoch_data = self.current_epoch
        
        # 重置当前epoch
        self.current_epoch = None
        self.phase_data.clear()
        
        return epoch_data
    
    def _save_csv(self, log_data):
        """同时保存为CSV格式"""
        csv_file = self.log_dir / f"{self.experiment_name}_time_log.csv"
        
        rows = []
        for epoch_data in log_data:
            row = {
                "epoch": epoch_data["epoch"],
                "total_time": epoch_data.get("total_time", 0),
                "batch_size": epoch_data.get("batch_size", 0),
                "learning_rate": epoch_data.get("learning_rate", 0),
                "model_name": epoch_data.get("model_name", "")
            }
            
            # 添加各阶段数据
            for phase, data in epoch_data.get("phases", {}).items():
                if isinstance(data, dict):
                    row[f"{phase}_time"] = data.get("duration", 0)
                    row[f"{phase}_percentage"] = data.get("percentage", 0)
                    row[f"{phase}_count"] = data.get("count", 0)
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        df.to_csv(csv_file, index=False)
    
    def record_phase(self, phase_name, duration):
        """直接记录一个阶段的用时"""
        # 确保 phase_data 中有这个阶段
        if phase_name not in self.phase_data:
            self.phase_data[phase_name] = []
        
        # 记录这个阶段
        self.phase_data[phase_name].append({
            "start": time.time() - duration,  # 估算开始时间
            "end": time.time(),
            "duration": duration
        })
        
        print(f"DEBUG: 直接记录阶段 '{phase_name}'，用时 {duration:.3f}秒")