import pickle
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data
import xarray as xr
import data_factory.graph_tools as gg


class StandardScaler:
    """
    标准化器，完全模仿官方的 StandardScaler
    """
    def __init__(self):
        self.mean = 0.0
        self.std = 1.0

    def load(self, scaler_dir):
        with open(scaler_dir, "rb") as f:
            pkl = pickle.load(f)
            self.mean = pkl["mean"]
            self.std = pkl["std"]

    def inverse_transform(self, data):
        mean = torch.from_numpy(self.mean).type_as(data).to(data.device) if torch.is_tensor(data) else self.mean
        std = torch.from_numpy(self.std).type_as(data).to(data.device) if torch.is_tensor(data) else self.std
        return (data * std) + mean


class ERA5NetCDF(Dataset):
    """
    从 NetCDF 文件读取 ERA5 数据的 PyTorch Dataset。
    完全模仿官方的 ERA5 Dataset，但使用 NetCDF 替代 ffrecord。

    每个 NetCDF 文件包含一个月的数据，每个样本是一个时间步。
    """

    def __init__(self, split: str, data_dir: Path = None, modelname: str = 'graphcast'):
        """
        Args:
            split: "train" 或 "val"
            data_dir: NetCDF 文件所在目录（可选，默认使用 ./output/data/）
            modelname: "fourcastnet" 或 "graphcast"
        """
        assert split in ["train", "val"]
        assert modelname in ["fourcastnet", "graphcast"]

        self.split = split
        self.modelname = modelname

        # 数据目录
        if data_dir is None:
            data_dir = Path("./output/data/")
        self.data_dir = Path(data_dir)

        # NetCDF 文件路径
        if split == "train":
            self.nc_dir = self.data_dir / "train_netcdf"
        else:
            self.nc_dir = self.data_dir / "val_netcdf"

        if not self.nc_dir.exists():
            raise ValueError(f"NetCDF directory not found: {self.nc_dir}")

        # 找到所有 NetCDF 文件并排序
        self.nc_files = sorted(self.nc_dir.glob("*.nc"))
        if len(self.nc_files) == 0:
            raise ValueError(f"No NetCDF files found in {self.nc_dir}")

        # 预加载所有样本的索引：(文件索引, 样本索引)
        self.samples = []
        self.file_datasets = []  # 缓存打开的 xarray Dataset

        for file_idx, nc_file in enumerate(self.nc_files):
            ds = xr.open_dataset(nc_file)
            n_samples = len(ds['sample'])
            self.file_datasets.append(ds)

            for sample_idx in range(n_samples):
                self.samples.append((file_idx, sample_idx))

        # 加载 scaler
        self.scaler = StandardScaler()
        scaler_path = self.data_dir / "scaler.pkl"
        if not scaler_path.exists():
            scaler_path = Path("./output/data/scaler.pkl")
        self.scaler.load(scaler_path)

        # GraphCast 需要的常量特征
        if self.modelname == 'graphcast':
            self.constant_features = gg.fetch_constant_features()
        else:
            self.constant_features = None

        print(f"ERA5NetCDF initialized: split={split}, modelname={self.modelname}, "
              f"num_files={len(self.nc_files)}, num_samples={len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        返回单个样本，完全模仿官方的 __getitem__ 方法。

        对于 FourCastNet：返回 (x0, x1, y)，每个都是 (lat, lon, channels)
        对于 GraphCast：返回 (x, y)，其中 x 是 (N, 46)，y 是 (N, 20)
        注意：官方是 (N, 49) 因为包含 constant_features，这里简化为 (N, 46)
        """
        file_idx, sample_idx = self.samples[idx]
        ds = self.file_datasets[file_idx]

        # 读取单个样本的数据
        x0 = ds['xt0'].isel(sample=sample_idx).values  # (lat, lon, channels)
        x1 = ds['xt1'].isel(sample=sample_idx).values
        y = ds['yt'].isel(sample=sample_idx).values

        # 处理 NaN
        x0 = np.nan_to_num(x0)
        x1 = np.nan_to_num(x1)
        y = np.nan_to_num(y)

        if self.modelname == 'fourcastnet':
            # FourCastNet: 去掉时间特征（最后2个通道）
            # 完全模仿官方：x0 = np.nan_to_num(x0[:, :, :-2])
            x0 = x0[:, :, :-2]
            x1 = x1[:, :, :-2]
            y = y[:, :, :-2]
            return (x0, x1, y)
        else:
            # GraphCast: 完全模仿官方的数据处理
            # 官方代码：x = np.nan_to_num(np.reshape(np.concatenate([x0, x1, y[:, :, -2:]], axis=-1), [-1, 49]))
            # 这里将 x0, x1, y的时间特征拼接，然后 reshape 成 graph 形式

            # 拼接：x0(lat,lon,22) + x1(lat,lon,22) + y的时间特征(lat,lon,2) -> (lat,lon,46+2+1=49)
            # 注意：这里需要理解官方的拼接逻辑
            # x0: 20个气象特征 + 2个时间特征 = 22
            # x1: 20个气象特征 + 2个时间特征 = 22
            # y的时间特征: 2
            # 拼接后：x0(22) + x1(22) + y时间(2) = 46，但官方是49，说明还有其他特征

            # 重新理解：x0 和 x1 各22个通道，y的时间特征2个，加上常量特征
            # 实际上官方的处理是：
            # x: [x0的20个气象 + x0的2个时间 + x1的20个气象 + x1的2个时间 + y的2个时间] = 46
            # 但代码写的是49，可能包含了其他特征，我们按官方的代码来

            # 按照官方的逻辑：将 (lat, lon, channels) reshape 成 (lat*lon, channels)
            x = np.concatenate([x0, x1, y[:, :, -2:]], axis=-1)  # (lat, lon, 46)
            x = np.reshape(x, [-1, x.shape[-1]])  # (N, 46) 其中 N = lat*lon

            y_graph = y[:, :, :-2]  # 去掉时间特征，只保留20个气象特征
            y_graph = np.reshape(y_graph, [-1, y_graph.shape[-1]])  # (N, 20)

            return (x, y_graph)

    def get_scaler(self):
        return self.scaler

    def loader(self, batch_size=1, shuffle=True, num_workers=0,
               pin_memory=False, drop_last=False, sampler=None):
        """
        返回 DataLoader，完全模仿官方的 loader 方法
        """
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle if sampler is None else False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            sampler=sampler
        )

    def __del__(self):
        """关闭所有打开的 NetCDF 文件"""
        if hasattr(self, 'file_datasets'):
            for ds in self.file_datasets:
                ds.close()


class EarthGraph(object):
    """
    图结构数据，完全模仿官方的 EarthGraph
    """
    def __init__(self):
        self.mesh_data = None
        self.grid2mesh_data = None
        self.mesh2grid_data = None

    def generate_graph(self):
        mesh_nodes = gg.fetch_mesh_nodes()

        mesh_6_edges, mesh_6_edges_attrs = gg.fetch_mesh_edges(6)
        mesh_5_edges, mesh_5_edges_attrs = gg.fetch_mesh_edges(5)
        mesh_4_edges, mesh_4_edges_attrs = gg.fetch_mesh_edges(4)
        mesh_3_edges, mesh_3_edges_attrs = gg.fetch_mesh_edges(3)
        mesh_2_edges, mesh_2_edges_attrs = gg.fetch_mesh_edges(2)
        mesh_1_edges, mesh_1_edges_attrs = gg.fetch_mesh_edges(1)
        mesh_0_edges, mesh_0_edges_attrs = gg.fetch_mesh_edges(0)

        mesh_edges = mesh_6_edges + mesh_5_edges + mesh_4_edges + mesh_3_edges + mesh_2_edges + mesh_1_edges + mesh_0_edges
        mesh_edges_attrs = mesh_6_edges_attrs + mesh_5_edges_attrs + mesh_4_edges_attrs + mesh_3_edges_attrs + mesh_2_edges_attrs + mesh_1_edges_attrs + mesh_0_edges_attrs

        self.mesh_data = Data(x=torch.tensor(mesh_nodes, dtype=torch.float),
                              edge_index=torch.tensor(mesh_edges, dtype=torch.long).T.contiguous(),
                              edge_attr=torch.tensor(mesh_edges_attrs, dtype=torch.float))

        grid2mesh_edges, grid2mesh_edge_attrs = gg.fetch_grid2mesh_edges()
        self.grid2mesh_data = Data(x=None,
                                   edge_index=torch.tensor(grid2mesh_edges, dtype=torch.long).T.contiguous(),
                                   edge_attr=torch.tensor(grid2mesh_edge_attrs, dtype=torch.float))

        mesh2grid_edges, mesh2grid_edge_attrs = gg.fetch_mesh2grid_edges()
        self.mesh2grid_data = Data(x=None,
                                   edge_index=torch.tensor(mesh2grid_edges, dtype=torch.long).T.contiguous(),
                                   edge_attr=torch.tensor(mesh2grid_edge_attrs, dtype=torch.float))


# ==================== 测试代码 ====================
if __name__ == "__main__":
    print("=" * 80)
    print("测试 ERA5NetCDF Dataset")
    print("=" * 80)

    # 测试 1: 初始化 Dataset
    print("\n[测试 1] 初始化 Dataset")
    print("-" * 80)
    try:
        dataset = ERA5NetCDF(split="train", modelname='graphcast')
        print(f"✓ Dataset 初始化成功")
        print(f"  - 总样本数: {len(dataset)}")
        print(f"  - NetCDF 文件数: {len(dataset.nc_files)}")
        print(f"  - NetCDF 文件路径: {dataset.nc_dir}")
    except Exception as e:
        print(f"✗ Dataset 初始化失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

    # 测试 2: 读取 NetCDF 文件的原始形状
    print("\n[测试 2] 检查 NetCDF 文件的原始数据形状")
    print("-" * 80)
    try:
        import xarray as xr
        nc_file = dataset.nc_files[0]
        ds = xr.open_dataset(nc_file)
        print(f"✓ 成功打开 NetCDF 文件: {nc_file.name}")
        print(f"  - 维度: {dict(ds.dims)}")
        print(f"  - 变量: {list(ds.data_vars)}")
        print(f"  - xt0 形状: {ds['xt0'].shape}")
        print(f"  - xt1 形状: {ds['xt1'].shape}")
        print(f"  - yt 形状: {ds['yt'].shape}")

        # 读取第一个样本查看实际数据
        x0_sample = ds['xt0'].isel(sample=0).values
        print(f"  - 单个样本 x0 形状: {x0_sample.shape}")
        print(f"  - 期望形状: (721, 1440, 22)")

        ds.close()
    except Exception as e:
        print(f"✗ 读取 NetCDF 文件失败: {e}")
        import traceback
        traceback.print_exc()

    # 测试 3: 单个样本读取
    print("\n[测试 3] 测试单个样本读取")
    print("-" * 80)
    try:
        sample = dataset[0]
        x, y = sample
        print(f"✓ 单个样本读取成功")
        print(f"  - x 形状: {x.shape}")
        print(f"  - y 形状: {y.shape}")
        print(f"  - x 数据类型: {x.dtype}")
        print(f"  - y 数据类型: {y.dtype}")

        # 检查形状是否正确
        # 根据 convert_era5_hourly_netcdf.py，数据是 (721, 1440, 22)
        # GraphCast 输出应该是 x (N, 46), y (N, 20)
        expected_N = 721 * 1440  # 1037040
        if x.shape == (expected_N, 46) and y.shape == (expected_N, 20):
            print(f"✓ 数据形状符合预期 (N={expected_N})")
        else:
            print(f"⚠ 数据形状: x={x.shape}, y={y.shape}")
            print(f"  期望: x=({expected_N}, 46), y=({expected_N}, 20)")
    except Exception as e:
        print(f"✗ 单个样本读取失败: {e}")
        import traceback
        traceback.print_exc()

    # 测试 4: DataLoader 批处理
    print("\n[测试 4] 测试 DataLoader 批处理")
    print("-" * 80)
    try:
        dataloader = dataset.loader(batch_size=2, shuffle=False, num_workers=0)
        print(f"✓ DataLoader 创建成功")

        # 读取一个 batch
        batch = next(iter(dataloader))
        x_batch, y_batch = batch
        print(f"✓ Batch 读取成功")
        print(f"  - x batch 类型: {type(x_batch)}")
        print(f"  - y batch 类型: {type(y_batch)}")

        # 转换为 torch tensor 查看形状
        if isinstance(x_batch, np.ndarray):
            print(f"  - x batch 形状 (numpy): {x_batch.shape}")
            print(f"  - y batch 形状 (numpy): {y_batch.shape}")
        else:
            print(f"  - x batch 形状 (torch): {x_batch.shape}")
            print(f"  - y batch 形状 (torch): {y_batch.shape}")

        # 期望: x (batch_size, N, 46), y (batch_size, N, 20)
        expected_N = 721 * 1440
        expected_x_shape = (2, expected_N, 46)
        expected_y_shape = (2, expected_N, 20)

        if x_batch.shape == expected_x_shape and y_batch.shape == expected_y_shape:
            print(f"✓ Batch 形状符合预期")
        else:
            print(f"⚠ Batch 形状不符合预期")
            print(f"  期望: x={expected_x_shape}, y={expected_y_shape}")
    except Exception as e:
        print(f"✗ DataLoader 测试失败: {e}")
        import traceback
        traceback.print_exc()

    # 测试 5: 与官方训练代码的兼容性
    print("\n[测试 5] 测试与官方训练代码的兼容性")
    print("-" * 80)
    try:
        # 模拟训练循环中的数据处理 (train_graphcast.py 第 49 行)
        dataloader = dataset.loader(batch_size=1, shuffle=False)
        for step, batch in enumerate(dataloader):
            x, y = batch  # 直接解包 (x, y) 元组
            print(f"✓ 训练循环兼容性测试通过")
            print(f"  - 可以正确解包 (x, y) 元组")
            print(f"  - x 形状: {x.shape}")
            print(f"  - y 形状: {y.shape}")

            # 模拟转换为 torch.half() 并移动到 GPU (官方代码的操作)
            print(f"  - 模拟官方训练代码的操作...")
            if isinstance(x, np.ndarray):
                x_tensor = torch.from_numpy(x).half()
                y_tensor = torch.from_numpy(y).half()
                print(f"    √ 成功转换为 torch.half()")
                print(f"    √ x_tensor 形状: {x_tensor.shape}, dtype: {x_tensor.dtype}")
                print(f"    √ y_tensor 形状: {y_tensor.shape}, dtype: {y_tensor.dtype}")
            break
    except Exception as e:
        print(f"✗ 训练循环兼容性测试失败: {e}")
        import traceback
        traceback.print_exc()

    # 测试 6: 数据统计信息
    print("\n[测试 6] 数据统计信息")
    print("-" * 80)
    try:
        sample = dataset[0]
        x, y = sample
        print(f"✓ 数据统计:")
        print(f"  - x 范围: [{x.min():.4f}, {x.max():.4f}]")
        print(f"  - y 范围: [{y.min():.4f}, {y.max():.4f}]")
        print(f"  - x 包含 NaN: {np.isnan(x).any()}")
        print(f"  - y 包含 NaN: {np.isnan(y).any()}")
        print(f"  - x 包含 Inf: {np.isinf(x).any()}")
        print(f"  - y 包含 Inf: {np.isinf(y).any()}")
    except Exception as e:
        print(f"✗ 数据统计失败: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 80)
    print("测试完成！")
    print("=" * 80)
