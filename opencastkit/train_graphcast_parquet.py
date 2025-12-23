import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from data_factory.parquet_datasets import ERA5Parquet, EarthGraph
from model.graphcast_sequential_ray import get_graphcast_module
from utils.params import get_graphcast_args
from utils.tools import load_model, save_model

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

SAVE_PATH = Path('./output/parquet_data/')
SAVE_PATH.mkdir(parents=True, exist_ok=True)


def train_one_epoch(epoch, model, criterion, data_loader, graph, optimizer, lr_scheduler):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    processed_batches = 0

    # 预先准备图结构参数
    try:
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
            # DataLoader 返回的是 (x, y) 元组
            # 与 ray 版本统一：DataLoader 会自动添加 batch 维度
            # 输入: x (batch_size, 2, H, W, C), y (batch_size, 1, H, W, C)
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                x, y = batch
            else:
                print(f"意外的 batch 格式: {type(batch)}")
                continue
            
            # 转换为 PyTorch 张量（与 ray 版本保持一致）
            if isinstance(x, np.ndarray):
                x = torch.from_numpy(x.copy()).float()
            elif isinstance(x, torch.Tensor):
                x = x.float()
            else:
                x = torch.tensor(x, dtype=torch.float32)
                
            if isinstance(y, np.ndarray):
                y = torch.from_numpy(y.copy()).float()
            elif isinstance(y, torch.Tensor):
                y = y.float()
            else:
                y = torch.tensor(y, dtype=torch.float32)
            
            # 调试：打印原始输入数据形状（与 ray 版本一致）
            if step % 10 == 0:
                print(f"原始输入数据形状:")
                print(f"  x: {x.shape}")  # [batch_size, 2, 721, 1440, 22]
                print(f"  y: {y.shape}")  # [batch_size, 1, 721, 1440, 22]
            
            # 与 ray 版本完全统一的数据处理
            # DataLoader 已经添加了 batch 维度: x (batch_size, 2, H, W, C), y (batch_size, 1, H, W, C)
            # 展平空间维度: (batch_size, time_steps, H, W, C) -> (batch_size, time_steps, H*W, C)
            batch_size, time_steps, height, width, features = x.shape
            num_grid_nodes = height * width
            
            # 重塑数据：将空间维度展平（与 ray 版本的 train_one_epoch 完全一致）
            x_reshaped = x.view(batch_size, time_steps, num_grid_nodes, features)
            y_reshaped = y.view(batch_size, -1, num_grid_nodes, features)
            
            # 调试：打印展平后数据形状（与 ray 版本一致）
            if step % 10 == 0:
                print(f"展平后数据形状:")
                print(f"  x: {x_reshaped.shape}")  # [batch_size, 2, 1038240, 22]
                print(f"  y: {y_reshaped.shape}")  # [batch_size, 1, 1038240, 22]
            
            # 移动到 GPU（与 ray 版本一致）
            x_reshaped = x_reshaped.cuda(non_blocking=True)
            y_reshaped = y_reshaped.cuda(non_blocking=True)
            
            # 构建完整的输入参数列表（与 ray 版本完全一致）
            # 第一个参数是gx（网格节点特征），后面是7个图结构参数
            model_input = [x_reshaped] + graph_params
            
            # 前向传播和训练（与 ray 版本完全一致）
            optimizer.zero_grad()
            try:
                with torch.cuda.amp.autocast():
                    # 将8个参数传递给模型
                    output = model(*model_input)
                    
                    # 调试：打印模型输出形状和目标形状（与 ray 版本一致）
                    if step % 10 == 0:
                        print(f"模型输出形状: {output.shape}")
                        print(f"目标形状: {y_reshaped.shape}")
                    
                    # 确保输出和目标形状匹配
                    # 如果模型输出多个时间步，只取第一个时间步
                    if output.shape[1] != y_reshaped.shape[1]:
                        if output.shape[1] > y_reshaped.shape[1]:
                            # 模型输出了多个时间步，只取第一个
                            output = output[:, :y_reshaped.shape[1], :, :]
                            if step % 10 == 0:
                                print(f"调整后输出形状: {output.shape}")
                        else:
                            print(f"警告: 模型输出时间步数 ({output.shape[1]}) 小于目标时间步数 ({y_reshaped.shape[1]})")
                    
                    loss = criterion(output, y_reshaped)
                
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                processed_batches += 1
                
                if step % 10 == 0:
                    print(f"Epoch {epoch}, Batch {step}, Loss: {loss.item():.6f}")
                    print("-" * 50)  # 分隔线，便于查看
                    
            except Exception as e:
                print(f"训练batch {step}时出错: {e}")
                import traceback
                traceback.print_exc()
                continue
                
        except Exception as e:
            print(f"训练 batch {step} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if processed_batches > 0:
        avg_loss = total_loss / processed_batches
        print(f"Epoch {epoch} 完成, 平均损失: {avg_loss:.6f}")
        return avg_loss
    else:
        print(f"Epoch {epoch} 警告: 没有成功处理任何 batch")
        return 0.0


@torch.no_grad()
def evaluate(data_loader, model, criterion, graph):
    """评估模型"""
    model.eval()
    total_loss = 0.0
    processed_batches = 0

    # 预先准备图结构参数
    try:
        graph_params = [
            graph.mesh_data.x.half().cuda(non_blocking=True),
            graph.mesh_data.edge_index.cuda(non_blocking=True),
            graph.mesh_data.edge_attr.half().cuda(non_blocking=True),
            graph.grid2mesh_data.edge_index.cuda(non_blocking=True),
            graph.grid2mesh_data.edge_attr.half().cuda(non_blocking=True),
            graph.mesh2grid_data.edge_index.cuda(non_blocking=True),
            graph.mesh2grid_data.edge_attr.half().cuda(non_blocking=True),
        ]
    except Exception as e:
        print(f"评估时准备图结构参数出错: {e}")
        return 0.0

    for step, batch in enumerate(data_loader):
        try:
            # DataLoader 返回的是 (x, y) 元组（与 train_one_epoch 一致）
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                x, y = batch
            else:
                continue
            
            # 转换为 PyTorch 张量（与 train_one_epoch 一致）
            if isinstance(x, np.ndarray):
                x = torch.from_numpy(x.copy()).float()
            elif isinstance(x, torch.Tensor):
                x = x.float()
            else:
                x = torch.tensor(x, dtype=torch.float32)
                
            if isinstance(y, np.ndarray):
                y = torch.from_numpy(y.copy()).float()
            elif isinstance(y, torch.Tensor):
                y = y.float()
            else:
                y = torch.tensor(y, dtype=torch.float32)
            
            # 与 train_one_epoch 完全统一的数据处理
            # DataLoader 已经添加了 batch 维度: x (batch_size, 2, H, W, C), y (batch_size, 1, H, W, C)
            batch_size, time_steps, height, width, features = x.shape
            num_grid_nodes = height * width
            
            # 重塑数据：将空间维度展平（与 train_one_epoch 完全一致）
            x_reshaped = x.view(batch_size, time_steps, num_grid_nodes, features)
            y_reshaped = y.view(batch_size, -1, num_grid_nodes, features)
            
            # 调试：打印数据形状（评估时每 50 个 batch 打印一次，减少输出）
            if step % 50 == 0:
                print(f"[评估] Batch {step} - 原始形状: x={x.shape}, y={y.shape}")
                print(f"[评估] Batch {step} - 展平后形状: x={x_reshaped.shape}, y={y_reshaped.shape}")
            
            # 移动到 GPU（与 train_one_epoch 一致）
            x_reshaped = x_reshaped.cuda(non_blocking=True)
            y_reshaped = y_reshaped.cuda(non_blocking=True)
            
            # 构建完整的输入参数列表（与 train_one_epoch 完全一致）
            model_input = [x_reshaped] + graph_params
            
            with torch.cuda.amp.autocast():
                output = model(*model_input)
                
                # 调试：打印模型输出形状（评估时每 50 个 batch 打印一次）
                if step % 50 == 0:
                    print(f"[评估] Batch {step} - 模型输出形状: {output.shape}, 目标形状: {y_reshaped.shape}")
                
                # 确保输出和目标形状匹配（与 train_one_epoch 一致）
                # 如果模型输出多个时间步，只取第一个时间步
                if output.shape[1] != y_reshaped.shape[1]:
                    if output.shape[1] > y_reshaped.shape[1]:
                        # 模型输出了多个时间步，只取第一个
                        output = output[:, :y_reshaped.shape[1], :, :]
                        if step % 50 == 0:
                            print(f"[评估] Batch {step} - 调整后输出形状: {output.shape}")
                    else:
                        print(f"[评估] 警告: 模型输出时间步数 ({output.shape[1]}) 小于目标时间步数 ({y_reshaped.shape[1]})")
                
                loss = criterion(output, y_reshaped)
            
            total_loss += loss.item()
            processed_batches += 1
            
        except Exception as e:
            print(f"评估 batch {step} 时出错: {e}")
            continue

    if processed_batches > 0:
        avg_loss = total_loss / processed_batches
        return avg_loss
    else:
        return 0.0


def train(args):
    """主训练函数"""
    # 初始化模型、优化器和损失函数
    model = get_graphcast_module(args)
    model = model.cuda()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    criterion = nn.MSELoss()

    # 生成图结构
    graph = EarthGraph()
    graph.generate_graph()

    # 加载数据集
    parquet_data_dir = Path("/home/wrg/OpenCastKit/data_factory/output/data_parquet")
    if not parquet_data_dir.exists():
        raise ValueError(f"Parquet 数据目录不存在: {parquet_data_dir}. 请先运行 convert_era5_hourly_parquet.py 生成数据。")
    
    train_dataset = ERA5Parquet(split="train", data_dir=parquet_data_dir, modelname='graphcast')
    val_dataset = ERA5Parquet(split="val", data_dir=parquet_data_dir, modelname='graphcast')
    
    train_dataloader = train_dataset.loader(
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    val_dataloader = val_dataset.loader(
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        drop_last=False
    )

    # 加载检查点
    checkpoint_path = SAVE_PATH / 'latest.pt'
    start_epoch, start_step, min_loss = load_model(
        model, optimizer=optimizer, lr_scheduler=lr_scheduler, path=checkpoint_path
    )
    
    print(f"开始训练，从 epoch {start_epoch} 开始，共 {args.epochs} 个 epoch")
    print(f"训练集样本数: {len(train_dataset)}, 验证集样本数: {len(val_dataset)}")

    # 训练循环
    for epoch in range(start_epoch, args.epochs):
        train_loss = train_one_epoch(epoch, model, criterion, train_dataloader, graph, optimizer, lr_scheduler)
        # lr_scheduler.step() 在 train_one_epoch 内部调用（如果需要的话）
        # 或者在这里调用：lr_scheduler.step(epoch)

        val_loss = evaluate(val_dataloader, model, criterion, graph)

        print(f"Epoch {epoch} | Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        # 保存模型
        save_model(model, epoch + 1, optimizer, lr_scheduler, SAVE_PATH / 'latest.pt')
        if val_loss < min_loss:
            min_loss = val_loss
            save_model(model, epoch + 1, optimizer, lr_scheduler, SAVE_PATH / 'best.pt')
            print(f"保存最佳模型，验证损失: {val_loss:.6f}")


def main():
    """主函数"""
    # 设置随机种子
    torch.manual_seed(2023)
    np.random.seed(2023)
    cudnn.benchmark = True

    # 获取参数
    args = get_graphcast_args()
    
    # 开始训练
    train(args)


if __name__ == '__main__':
    # 内存优化配置
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # 设置 GPU 内存限制（可选）
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.8)
    
    main()

