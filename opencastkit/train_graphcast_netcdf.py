"""
GraphCast 训练脚本 - NetCDF 版本
去除 hfai 依赖，使用纯 PyTorch + NetCDF
完全参考 Ray 版本的简化逻辑，适配 NetCDF 数据格式
"""

import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from data_factory.netcdf_datasets import ERA5NetCDF, EarthGraph
from model.graphcast_sequential_ray import get_graphcast_module
from utils.params import get_graphcast_args
from utils.tools import load_model, save_model

SAVE_PATH = Path('./output/graphcast_netcdf/')
SAVE_PATH.mkdir(parents=True, exist_ok=True)


def train_one_epoch(epoch, model, criterion, data_loader, graph, optimizer, lr_scheduler):
    """
    训练一个 epoch
    参考 Ray 版本的逻辑，适配 NetCDF 数据格式
    """
    model.train()
    total_loss = 0.0
    processed_batches = 0

    # 预先准备图结构参数（模仿官方的 input_x）
    # 注意：这里是7个图结构参数，第1个参数位置留给 grid data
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
            # NetCDF Dataset 返回 (x, y) 元组
            # x: (batch_size, N, 46) 其中 N = 721*1440 = 1037040
            # y: (batch_size, N, 20)
            x, y = batch

            # 转换为 half 精度并移动到 GPU
            x = x.half().cuda(non_blocking=True)
            y = y.half().cuda(non_blocking=True)

            if step == 0:
                print(f"输入数据形状:")
                print(f"  x: {x.shape}")  # 期望: [batch_size, 1037040, 46]
                print(f"  y: {y.shape}")  # 期望: [batch_size, 1037040, 20]

            # 构建完整的输入参数列表
            # 第一个参数是 gx（网格节点特征），后面是7个图结构参数
            model_input = [x] + graph_params

        except Exception as e:
            print(f"处理 batch {step} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue

        # 前向传播和训练
        optimizer.zero_grad()

        try:
            with torch.cuda.amp.autocast():
                # 将8个参数传递给模型
                output = model(*model_input)

                if step == 0:
                    print(f"模型输出形状: {output.shape}")
                    print(f"目标形状: {y.shape}")

                # 计算损失
                loss = criterion(output, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            processed_batches += 1

            if step % 10 == 0:
                print(f"Epoch {epoch}, Step {step}/{len(data_loader)}, Loss: {loss.item():.6f}")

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
    """
    评估模型
    """
    model.eval()
    total_loss = 0.0
    processed_batches = 0

    # 预先准备图结构参数
    graph_params = [
        graph.mesh_data.x.half().cuda(non_blocking=True),
        graph.mesh_data.edge_index.cuda(non_blocking=True),
        graph.mesh_data.edge_attr.half().cuda(non_blocking=True),
        graph.grid2mesh_data.edge_index.cuda(non_blocking=True),
        graph.grid2mesh_data.edge_attr.half().cuda(non_blocking=True),
        graph.mesh2grid_data.edge_index.cuda(non_blocking=True),
        graph.mesh2grid_data.edge_attr.half().cuda(non_blocking=True),
    ]

    for step, batch in enumerate(data_loader):
        try:
            x, y = batch
            x = x.half().cuda(non_blocking=True)
            y = y.half().cuda(non_blocking=True)

            model_input = [x] + graph_params

            with torch.cuda.amp.autocast():
                output = model(*model_input)
                loss = criterion(output, y)

            total_loss += loss.item()
            processed_batches += 1

        except Exception as e:
            print(f"评估 batch {step} 时出错: {e}")
            continue

    avg_loss = total_loss / processed_batches if processed_batches > 0 else 0.0
    return avg_loss


def train(args):
    """
    主训练函数，完全不使用分布式训练
    """
    print("=" * 80)
    print("GraphCast 训练 - NetCDF 版本")
    print("=" * 80)

    # 初始化模型
    model = get_graphcast_module(args)
    model = model.cuda()

    print(f"模型已加载到 GPU")

    # 优化器（完全模仿 Ray 版本的简单配置）
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    criterion = nn.MSELoss()

    # 生成图结构
    print("生成图结构...")
    graph = EarthGraph()
    graph.generate_graph()
    print(f"图结构生成完成")

    # 加载数据集
    print("加载数据集...")
    data_dir = Path("./output/data/")
    train_dataset = ERA5NetCDF(split="train", data_dir=data_dir, modelname='graphcast')
    val_dataset = ERA5NetCDF(split="val", data_dir=data_dir, modelname='graphcast')

    print(f"训练集样本数: {len(train_dataset)}")
    print(f"验证集样本数: {len(val_dataset)}")

    # DataLoader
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

    print(f"DataLoader 创建完成")
    print(f"训练 batch 数: {len(train_dataloader)}")
    print(f"验证 batch 数: {len(val_dataloader)}")

    # 加载检查点
    start_epoch, _, min_loss = load_model(
        model, optimizer, lr_scheduler, loss_scaler=None, path=SAVE_PATH / 'latest.pt'
    )

    print(f"开始训练，共 {args.epochs} 个 epoch，从 epoch {start_epoch} 开始")
    print(f"当前最小验证损失: {min_loss:.6f}")
    print("=" * 80)

    # 训练循环
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*80}")

        train_loss = train_one_epoch(
            epoch, model, criterion, train_dataloader, graph,
            optimizer, lr_scheduler
        )

        val_loss = evaluate(val_dataloader, model, criterion, graph)

        print(f"\nEpoch {epoch} 结果:")
        print(f"  训练损失: {train_loss:.6f}")
        print(f"  验证损失: {val_loss:.6f}")

        # 在每个 epoch 结束后调用学习率调度器
        lr_scheduler.step()

        # 保存模型
        print(f"保存模型...")
        save_model(model, epoch + 1, optimizer, lr_scheduler, SAVE_PATH / 'latest.pt')

        if val_loss < min_loss:
            min_loss = val_loss
            save_model(model, epoch + 1, optimizer, lr_scheduler, SAVE_PATH / 'best.pt')
            print(f"✓ 保存最佳模型，验证损失: {val_loss:.6f}")

    print("\n" + "=" * 80)
    print("训练完成！")
    print("=" * 80)


def main():
    """
    主函数
    """
    # 固定随机种子
    torch.manual_seed(2023)
    np.random.seed(2023)
    cudnn.benchmark = True

    # 获取参数
    args = get_graphcast_args()

    print(f"训练参数:")
    print(f"  batch_size: {args.batch_size}")
    print(f"  lr: {args.lr}")
    print(f"  weight_decay: {args.weight_decay}")
    print(f"  epochs: {args.epochs}")

    # 开始训练
    train(args)


if __name__ == '__main__':
    # 内存优化配置
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:128')

    # TF32 设置（加速训练）
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    main()
