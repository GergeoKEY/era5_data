import os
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
import ray
import logging


SAVE_PATH = Path('./output/graphcast/')
SAVE_PATH.mkdir(parents=True, exist_ok=True)


def train_one_epoch(epoch, model, criterion, data_loader, graph, optimizer, lr_scheduler):
    model.train()
    total_loss = 0.0
    processed_batches = 0

    # 预先准备图结构参数
    try:
        # 注意：这些参数需要与模型期望的顺序匹配
        graph_params = [
            graph.mesh_data.x.half().cuda(non_blocking=True),  # mx
            graph.mesh_data.edge_index.cuda(non_blocking=True),  # me_i
            graph.mesh_data.edge_attr.half().cuda(non_blocking=True),  # me_x
            graph.grid2mesh_data.edge_index.cuda(non_blocking=True),  # g2me_i
            graph.grid2mesh_data.edge_attr.half().cuda(non_blocking=True),  # g2me_x
            graph.mesh2grid_data.edge_index.cuda(non_blocking=True),  # m2ge_i
            graph.mesh2grid_data.edge_attr.half().cuda(non_blocking=True),  # m2ge_x
        ]
        print("图结构参数准备完成")
        
    except Exception as e:
        print(f"准备图结构参数时出错: {e}")
        return 0.0

    for step, batch in enumerate(data_loader):
        try:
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
                print(f"  x: {x.shape}")  # [1, 2, 721, 1440, 22]
                print(f"  y: {y.shape}")  # [1, 1, 721, 1440, 22]
                
                # 重塑数据：将空间维度展平
                batch_size, time_steps, height, width, features = x.shape
                num_grid_nodes = height * width
                
                # 重塑为 [batch_size, time_steps, num_grid_nodes, features]
                x_reshaped = x.view(batch_size, time_steps, num_grid_nodes, features)
                y_reshaped = y.view(batch_size, -1, num_grid_nodes, features)
                
                print(f"展平后数据形状:")
                print(f"  x: {x_reshaped.shape}")  # [1, 2, 1038240, 22]
                print(f"  y: {y_reshaped.shape}")  # [1, 1, 1038240, 22]
                
                # 移动到GPU
                x_reshaped = x_reshaped.cuda(non_blocking=True)
                y_reshaped = y_reshaped.cuda(non_blocking=True)
                
                # 构建完整的输入参数列表
                # 第一个参数是gx（网格节点特征），后面是7个图结构参数
                model_input = [x_reshaped] + graph_params
                
            else:
                print(f"意外的batch格式: {type(batch)}")
                continue
                
        except Exception as e:
            print(f"处理batch {step}时出错: {e}")
            continue

        # 前向传播和训练
        optimizer.zero_grad()
        try:
            with torch.cuda.amp.autocast():
                # 将8个参数传递给模型
                output = model(*model_input)
                
                print(f"模型输出形状: {output.shape}")
                print(f"目标形状: {y_reshaped.shape}")
                
                # 确保输出和目标形状匹配
                # 如果形状不匹配，可能需要调整
                loss = criterion(output, y_reshaped)
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            processed_batches += 1
            
            if step % 10 == 0:
                print(f"Epoch {epoch}, Batch {step}, Loss: {loss.item():.6f}")
                
        except Exception as e:
            print(f"训练batch {step}时出错: {e}")
            import traceback
            traceback.print_exc()
            continue
        
    # 修正学习率调度器调用顺序
    if processed_batches > 0:
        avg_loss = total_loss / processed_batches
        print(f"Epoch {epoch} 完成, 平均损失: {avg_loss:.6f}")
        lr_scheduler.step()  # 在optimizer.step()之后调用
        return avg_loss
    else:
        print(f"Epoch {epoch} 警告: 没有成功处理任何batch")
        return 0.0

def train(args):


    # Initialize model, optimizer, and criterion
    model = get_graphcast_module(args)
    model = model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    criterion = nn.MSELoss()

    graph = EarthGraph()
    graph.generate_graph()

    output_dir_for_ray = Path("./data_factory/output/ray_data")
    output_dir_for_ray.mkdir(exist_ok=True, parents=True) # 确保输出目录存在

    # --- 主执行流程 ---
    print("\n--- Starting data dumping to Ray object store ---")
    # 调用函数，处理所有月份的数据，并将其引用保存到 ray_object_refs.pkl
    saved_object_refs_map = dump_era5_to_ray(output_dir_for_ray)
    for key in saved_object_refs_map:
        logging.info(f"Key: {key}, ObjectRef: {saved_object_refs_map[key]}")    


    # --- 使用 Ray Dataset 进行数据加载和划分 ---
    print("\n--- Data dumping complete. Now generating Ray Datasets from object store ---")
    all_fetched_ds = generate_ray_datasets(saved_object_refs_map) 
    full_train_ds, full_test_ds = all_fetched_ds 

    train_gc_data_handler = ERA5RayDataset(ray_dataset=full_train_ds, split="train", modelname="graphcast")
    val_gc_data_handler = ERA5RayDataset(ray_dataset=full_test_ds, split="val", modelname="graphcast")

    preprocessing_batch_size = 2
    preprocessing_num_workers = 2

    processed_train_gc_ds = train_gc_data_handler.preprocessed_dataset(
        batch_size=preprocessing_batch_size, num_workers=preprocessing_num_workers
    )
    
    processed_val_gc_ds = val_gc_data_handler.preprocessed_dataset(
        batch_size=preprocessing_batch_size, num_workers=preprocessing_num_workers
    )

    shuffled_train_gc_ds = processed_train_gc_ds.random_shuffle(seed=43) # Different seed for GC
    gc_train_iter = shuffled_train_gc_ds.iter_batches(batch_size=4)
  
    shuffled_val_gc_ds =  processed_val_gc_ds.random_shuffle(seed=43) # Different seed for GC
    gc_val_iter = shuffled_val_gc_ds.iter_batches(batch_size=4)

    start_epoch, start_step, min_loss = load_model(model, optimizer=optimizer, lr_scheduler=lr_scheduler, path=SAVE_PATH / 'latest.pt')


    # Training loop
    for epoch in range(start_epoch, args.epochs):
        train_loss = train_one_epoch(epoch, model, criterion, gc_train_iter, graph, optimizer, lr_scheduler)
        lr_scheduler.step(epoch)

        val_loss = graphcast_evaluate(gc_val_iter, graph, model, criterion)

        print(f"Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")

        # Save model
        save_model(model, epoch, optimizer, lr_scheduler, SAVE_PATH / 'latest.pt')
        if val_loss < min_loss:
            min_loss = val_loss
            save_model(model, epoch, optimizer, lr_scheduler, SAVE_PATH / 'best.pt')


def main():
    args = get_graphcast_args()
    train(args)


if __name__ == '__main__':

    # 内存优化配置
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # 设置GPU内存限制
    torch.cuda.set_per_process_memory_fraction(0.8)
    # --- Ray 初始化 ---
    try:
        ray.init(ignore_reinit_error=True, logging_level="INFO")
        print("Ray initialized successfully.")
    except Exception as e:
        print(f"Error initializing Ray: {e}")
        exit()

    torch.manual_seed(2023)
    np.random.seed(2023)
    cudnn.benchmark = True
    # rank = int(os.environ.get("RANK", "0"))  
    # gpus = torch.cuda.device_count() 

    args = get_graphcast_args()
    train(args)
