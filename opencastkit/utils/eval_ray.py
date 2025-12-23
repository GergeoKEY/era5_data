import torch
import torch.distributed as dist
from typing import List
import numpy as np


@torch.no_grad()
def fourcastnet_pretrain_evaluate(data_loader, model, criterion):
    loss = torch.tensor(0., device="cuda")
    count = torch.tensor(1e-5, device="cuda")

    # switch to evaluation mode
    model.eval()
    for batch in data_loader:
        _, x, y = [x.half().cuda(non_blocking=True) for x in batch]
        x = x.transpose(3, 2).transpose(2, 1)
        y = y.transpose(3, 2).transpose(2, 1)

        with torch.cuda.amp.autocast():
            out = model(x)
            tmp_loss = criterion(out, y)
            if torch.isnan(tmp_loss).int().sum() == 0:
                count += 1
                loss += tmp_loss

    dist.all_reduce(loss, group=dist.group.WORLD) 
    dist.all_reduce(count, group=dist.group.WORLD)

    loss_val = 0
    if dist.get_rank() == 0:
        loss_val = loss.item() / count.item()
    return loss_val


@torch.no_grad()
def fourcastnet_finetune_evaluate(data_loader, model, criterion):
    loss = torch.tensor(0., device="cuda")
    count = torch.tensor(1e-5, device="cuda")

    # switch to evaluation mode
    model.eval()
    for batch in data_loader:
        xt0, xt1, xt2 = [x.half().cuda(non_blocking=True) for x in batch]
        xt0 = xt0.transpose(3, 2).transpose(2, 1)
        xt1 = xt1.transpose(3, 2).transpose(2, 1)
        xt2 = xt2.transpose(3, 2).transpose(2, 1)

        with torch.cuda.amp.autocast():
            out = model(xt0)
            loss += criterion(out, xt1)
            out = model(out)
            loss += criterion(out, xt2)
        count += 1

    dist.all_reduce(loss, group=dist.group.WORLD)
    dist.all_reduce(count, group=dist.group.WORLD)

    loss_val = 0
    if dist.get_rank() == 0:
        loss_val = loss.item() / count.item()
    return loss_val



def preprocess_batch(batch, use_half_precision=True, reduce_resolution=False):
    """统一的数据预处理函数"""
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
        
        # 可选：降低分辨率
        if reduce_resolution and x.shape[2] > 180:
            scale_factor = 4
            # 使用连续的内存布局
            x = x[:, :, ::scale_factor, ::scale_factor, :].contiguous()
            y = y[:, :, ::scale_factor, ::scale_factor, :].contiguous()
        
        # 重塑数据：将空间维度展平
        batch_size, time_steps, height, width, features = x.shape
        num_grid_nodes = height * width
        
        # 使用reshape而不是view，因为reshape会自动处理连续性问题
        x_reshaped = x.reshape(batch_size, time_steps, num_grid_nodes, features)
        y_reshaped = y.reshape(batch_size, -1, num_grid_nodes, features)
        
        # 使用半精度
        if use_half_precision:
            x_reshaped = x_reshaped.half()
            y_reshaped = y_reshaped.half()
        
        return x_reshaped, y_reshaped
    
    return None, None

@torch.no_grad()
def graphcast_evaluate(data_loader, graph, model, criterion):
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
            graph.mesh2grid_data.edge_attr.half().cuda(non_blocking=True)
        ]
    except Exception as e:
        print(f"评估时准备图结构参数出错: {e}")
        return 0.0

    with torch.no_grad():
        for step, batch in enumerate(data_loader):
            try:
                # 使用新的预处理函数，不降低分辨率
                x_reshaped, y_reshaped = preprocess_batch(batch, use_half_precision=True, reduce_resolution=False)
                
                if x_reshaped is None:
                    continue
                
                print(f"评估 - 展平后数据形状:")
                print(f"  x_reshaped: {x_reshaped.shape}")
                print(f"  y_reshaped: {y_reshaped.shape}")
                
                # 移动到GPU
                x_reshaped = x_reshaped.cuda(non_blocking=True)
                y_reshaped = y_reshaped.cuda(non_blocking=True)
                
                # 构建输入
                model_input = [x_reshaped] + graph_params
                
                with torch.cuda.amp.autocast():
                    output = model(*model_input)
                    
                    # 调整输出形状：只取第一个时间步
                    if output.shape[1] == 2 and y_reshaped.shape[1] == 1:
                        output = output[:, 0:1, :, :]
                    
                    loss = criterion(output, y_reshaped)
                
                total_loss += loss.item()
                processed_batches += 1
                
            except torch.cuda.OutOfMemoryError as e:
                print(f"评估batch {step}时GPU内存不足: {e}")
                print("建议启用降低分辨率选项")
                continue
            except Exception as e:
                print(f"评估batch {step}时出错: {e}")
                import traceback
                traceback.print_exc()
                continue

    if processed_batches > 0:
        avg_loss = total_loss / processed_batches
        print(f"评估完成，平均损失: {avg_loss:.6f}")
        return avg_loss
    else:
        print("评估未处理任何batch")
        return 0.0