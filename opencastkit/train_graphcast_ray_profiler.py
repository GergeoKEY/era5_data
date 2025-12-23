import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from data_factory.ray_dataset import ERA5RayDataset, EarthGraph
from model.graphcast_sequential_ray import get_graphcast_module
from utils.params import get_graphcast_args
from utils.tools import load_model, save_model
from utils.eval_ray import graphcast_evaluate
from data_factory.convert_era5_hourly_ray import dump_era5_to_ray, generate_ray_datasets
from profiler.train_profiler import EnhancedTrainingProfiler
from profiler.train_time_profiler import TrainingTimeLogger
import ray
import logging
import time

import ray
from ray.data import Dataset

SAVE_PATH = Path('./output/graphcast/')
SAVE_PATH.mkdir(parents=True, exist_ok=True)



def train_one_epoch_with_profiling(epoch, model, criterion, data_loader, graph, 
                                   optimizer, lr_scheduler, profiler, time_logger):
    model.train()
    total_loss = 0.0
    processed_batches = 0
    
    # 预先准备图结构参数
    profiler.start_phase(f"whole_epoch_{epoch}")


    # 启动图结构参数准备阶段
    profiler.start_phase(f'epoch_{epoch}_graph_data_preparation')
    time_logger.start_phase(f'epoch_{epoch}_graph_data_preparation')
    graph_params = [
        graph.mesh_data.x.half().cuda(non_blocking=True),
        graph.mesh_data.edge_index.cuda(non_blocking=True),
        graph.mesh_data.edge_attr.half().cuda(non_blocking=True),
        graph.grid2mesh_data.edge_index.cuda(non_blocking=True),
        graph.grid2mesh_data.edge_attr.half().cuda(non_blocking=True),
        graph.mesh2grid_data.edge_index.cuda(non_blocking=True),
        graph.mesh2grid_data.edge_attr.half().cuda(non_blocking=True)
    ]
    profiler.end_phase(f'epoch_{epoch}_graph_data_preparation')
    time_logger.end_phase(f'epoch_{epoch}_graph_data_preparation')


    # 启动数据集执行触发阶段
    data_iter = iter(data_loader)
    step = 0
    
    while True:
        print(f"\nEpoch {epoch}, Batch {step} 开始处理...")
        profiler.start_phase(f'epoch_{epoch}_{step}_ray_dataset_execution')
        time_logger.start_phase(f'epoch_{epoch}_{step}_ray_dataset_execution')
        
        try:
            batch = next(data_iter)
        except StopIteration:
            profiler.end_phase(f'epoch_{epoch}_{step}_ray_dataset_execution')
            time_logger.end_phase(f'epoch_{epoch}_{step}_ray_dataset_execution')
            print(f"Epoch {epoch}: 数据集迭代器耗尽，结束训练循环。")
            profiler.end_phase(f"whole_epoch_{epoch}")
            return total_loss / processed_batches if processed_batches > 0 else 0.0
        
        profiler.end_phase(f'epoch_{epoch}_{step}_ray_dataset_execution')
        time_logger.end_phase(f'epoch_{epoch}_{step}_ray_dataset_execution')
        
    
        # 启动数据加载和预处理阶段
        profiler.start_phase(f'epoch_{epoch}_{step}_batch_data_processing')
        time_logger.start_phase(f'epoch_{epoch}_{step}_batch_data_processing')
  
        if isinstance(batch, dict) and 'x' in batch and 'y' in batch:
            x_data = batch['x']
            y_data = batch['y']
                
            # 处理输入数据
            if isinstance(x_data, str):
                x_array = np.array(ast.literal_eval(x_data))
            elif isinstance(x_data, np.ndarray):
                x_array = x_data.copy() if not x_data.flags.writeable else x_data
            else:
                x_array = np.array(x_data)
                
            if isinstance(y_data, str):
                y_array = np.array(ast.literal_eval(y_data))
            elif isinstance(y_data, np.ndarray):
                y_array = y_data.copy() if not y_data.flags.writeable else y_data
            else:
                y_array = np.array(y_data)
                
            # 转换为PyTorch张量
            x = torch.from_numpy(x_array.copy()).float()
            y = torch.from_numpy(y_array.copy()).float()
                
            print(f"原始输入数据形状:")
            print(f"  x: {x.shape}")  
            print(f"  y: {y.shape}")  
                
            # 重塑数据：将空间维度展平
            batch_size, time_steps, height, width, features = x.shape
            num_grid_nodes = height * width
                
            # 重塑为 [batch_size, time_steps, num_grid_nodes, features]
            x_reshaped = x.view(batch_size, time_steps, num_grid_nodes, features)
            y_reshaped = y.view(batch_size, -1, num_grid_nodes, features)
            
        if x_reshaped is None:
            continue
             
        print(f"Epoch {epoch}, Batch {step} - 处理后数据形状:")
        print(f"  x_reshaped: {x_reshaped.shape}")
        print(f"  y_reshaped: {y_reshaped.shape}")
        profiler.end_phase(f'epoch_{epoch}_{step}_batch_data_processing')
        time_logger.end_phase(f'epoch_{epoch}_{step}_batch_data_processing')
            
        # 启动数据传输到GPU阶段
        profiler.start_phase(f'epoch_{epoch}_{step}_data_transfer_to_gpu')
        time_logger.start_phase(f'epoch_{epoch}_{step}_data_transfer_to_gpu')

        x_reshaped = x_reshaped.cuda(non_blocking=True)
        y_reshaped = y_reshaped.cuda(non_blocking=True)
        model_input = [x_reshaped] + graph_params   
        profiler.end_phase(f'epoch_{epoch}_{step}_data_transfer_to_gpu')
        time_logger.end_phase(f'epoch_{epoch}_{step}_data_transfer_to_gpu')

        # 阶段2: 模型前向传播
        profiler.start_phase(f'epoch_{epoch}_{step}_model_forward_pass')
        time_logger.start_phase(f'epoch_{epoch}_{step}_model_forward_pass')
        optimizer.zero_grad()
        try:
            with torch.cuda.amp.autocast():
                output = model(*model_input)
                
                # 调整输出形状
                if output.shape[1] == 2 and y_reshaped.shape[1] == 1:
                    output = output[:, 0:1, :, :]
                loss = criterion(output, y_reshaped)
        except Exception as e:
            profiler.end_phase(f'epoch_{epoch}_{step}_model_forward_pass')
            time_logger.end_phase(f'epoch_{epoch}_{step}_model_forward_pass')
            print(f"前向传播时出错: {e}")
            import traceback
            traceback.print_exc()
            continue
        profiler.end_phase(f'epoch_{epoch}_{step}_model_forward_pass')
        time_logger.end_phase(f'epoch_{epoch}_{step}_model_forward_pass')
        
        # 阶段3: 反向传播
        profiler.start_phase(f'epoch_{epoch}_{step}_backward_pass')
        time_logger.start_phase(f'epoch_{epoch}_{step}_backward_pass')
        try:
            scaler = torch.cuda.amp.GradScaler()
            scaler.scale(loss).backward()
            profiler.end_phase(f'epoch_{epoch}_{step}_backward_pass')
            time_logger.end_phase(f'epoch_{epoch}_{step}_backward_pass')
            
            # 阶段4: 梯度裁剪和优化器更新
            profiler.start_phase(f'epoch_{epoch}_{step}_optimizer_step')
            time_logger.start_phase(f'epoch_{epoch}_{step}_optimizer_step')
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        except Exception as e:
            profiler.end_phase('backward_pass')
            time_logger.end_phase(f'epoch_{epoch}_{step}_backward_pass')
            print(f"反向传播或优化器更新时出错: {e}")
            import traceback
            traceback.print_exc()
            continue
        profiler.end_phase(f'epoch_{epoch}_{step}_optimizer_step')
        time_logger.end_phase(f'epoch_{epoch}_{step}_optimizer_step')
        
        total_loss += loss.item()
        processed_batches += 1
        
        # 阶段5: 清理和同步
        profiler.start_phase(f'epoch_{epoch}_{step}_cleanup_and_sync')
        time_logger.start_phase(f'epoch_{epoch}_{step}_cleanup_and_sync')
        if step % 5 == 0:
            torch.cuda.empty_cache()
        profiler.end_phase(f'epoch_{epoch}_{step}_cleanup_and_sync')
        time_logger.end_phase(f'epoch_{epoch}_{step}_cleanup_and_sync')
        
        # 记录整个batch的时间
        if step % 5 == 0:
            print(f"Epoch {epoch}, Batch {step}, Loss: {loss.item():.6f}")
        step += 1
        
def run_training_experiment(args, profiler, time_logger):
    print("开始训练实验...")
    print(f"实验配置: {args}")
    
    # 初始化返回变量
    model = None
    train_losses = []
    final_summary = {}
    io_percentage = 0.0
    
    try:
        # 0. 模型初始化阶段
        print("\n阶段0: 模型初始化")
        graph = EarthGraph()
        graph.generate_graph()
        
        model = get_graphcast_module(args)
        model = model.cuda()
        
        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        
        # 1. 数据集准备阶段
        profiler.start_phase('experiment_dataset_preparation')
        profiler.start_phase('netcdf_data_loading')
        print("\n阶段1: 数据集准备")

        output_dir_for_ray = Path("./data_factory/output/ray_data")
        output_dir_for_ray.mkdir(exist_ok=True, parents=True)

        # --- 主执行流程 ---
        print("\n--- Starting data dumping to Ray object store ---")
        saved_object_refs_map = dump_era5_to_ray(output_dir_for_ray)
        for key in saved_object_refs_map:
            logging.info(f"Key: {key}, ObjectRef: {saved_object_refs_map[key]}")    

        # --- 使用 Ray Dataset 进行数据加载和划分 ---
        print("\n--- Data dumping complete. Now generating Ray Datasets from object store ---")
        all_fetched_ds = generate_ray_datasets(saved_object_refs_map) 
        full_train_ds, _ = all_fetched_ds 
        profiler.end_phase('netcdf_data_loading')

        # 剖析数据预处理
        profiler.start_phase('data_preprocessing_pipeline')
        train_gc_data_handler = ERA5RayDataset(ray_dataset=full_train_ds, split="train", modelname="graphcast")
        processed_train_ds = train_gc_data_handler.preprocessed_dataset(batch_size=args.batch_size, num_workers=args.ray_worker_num)
        shuffled_train_ds = processed_train_ds.random_shuffle(seed=43)
        profiler.end_phase('data_preprocessing_pipeline')
        
        # 剖析数据迭代
        profiler.start_phase('data_iteration_setup')
        gc_train_iter = shuffled_train_ds.iter_batches(batch_size=args.batch_size)
        profiler.end_phase('data_iteration_setup')
        profiler.end_phase('experiment_dataset_preparation') 
        
        # 3. 训练阶段
        profiler.start_phase('experiment_training_phase')
        print("\n阶段3: 模型训练")
        
        train_losses = []
        for epoch in range(args.epochs):
            print(f"\nEpoch {epoch + 1}/{args.epochs}")
            
            # 开始记录当前epoch
            time_logger.record_epoch_start(
                epoch=epoch,
                total_epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                model_name="GraphCast"
            )
            
            
            # 训练一个epoch
            train_loss = train_one_epoch_with_profiling(
                epoch, model, criterion, gc_train_iter, graph, 
                optimizer, lr_scheduler, profiler, time_logger)
            
            train_losses.append(train_loss)

            
            # 记录epoch结束
            epoch_stats = time_logger.record_epoch_end()
            if epoch_stats:
                print(f"Epoch {epoch} 完成, 损失: {train_loss:.6f}, 总时间: {epoch_stats['total_time']:.2f}秒")
         

            ray_stats = shuffled_train_ds.stats()
            print(ray_stats)
            
            # [可选] 将日志保存到文件，防止控制台刷屏被覆盖
            with open(f"./ray_logs/ray_stats_epoch_{epoch}.txt", "w") as f:
                f.write(ray_stats)
            
        profiler.end_phase('experiment_training_phase') 

    except Exception as e:
        print(f"运行训练实验时出错: {e}")
        return model, train_losses, final_summary, io_percentage
    
    # 4. 实验结果分析
    print("\n阶段4: 实验结果分析")
    summary = profiler.get_summary()
        
    print("\n" + "="*80)
    print("增强版训练性能分析报告")
    print("="*80)
        
    # 绘制图表
    profiler.plot_pipeline_analysis("./profiler_output/pipeline_analysis.png")
    
    # 保存详细报告
    profiler.print_enhanced_report()
    return model, train_losses, final_summary, io_percentage

def main():
    # 解析参数
    args = get_graphcast_args()
    
    # 初始化性能剖析器
    profiler = EnhancedTrainingProfiler()
    time_logger =  TrainingTimeLogger()
    
    try:
        model, train_losses, summary, io_percentage = run_training_experiment(
            args, profiler, time_logger
        )
        
        if model is None:
            print("警告: 模型训练未完成，可能出现了错误")
            return
        
        # 打印最终报告
        print("\n" + "="*80)
        print("实验完成！")
        print("="*80)
        # 保存模型
        if hasattr(args, 'save_model') and args.save_model:
            save_model(model, args.epochs, None, None, 'output/final_model.pt')
        
    except KeyboardInterrupt:
        print("\n实验被用户中断")
    except Exception as e:
        print(f"\n实验出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()