import pickle
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data
import tensorflow as tf
import data_factory.graph_tools as gg


class StandardScaler:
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


def parse_tfrecord_example(example_proto):
    """解析 TFRecord 的单个样本"""
    feature_description = {
        'step': tf.io.FixedLenFeature([], tf.int64),
        'sample_idx': tf.io.FixedLenFeature([], tf.int64),
        'height': tf.io.FixedLenFeature([], tf.int64),
        'width': tf.io.FixedLenFeature([], tf.int64),
        'channels': tf.io.FixedLenFeature([], tf.int64),
        'xt0': tf.io.FixedLenFeature([], tf.string),
        'xt1': tf.io.FixedLenFeature([], tf.string),
        'yt': tf.io.FixedLenFeature([], tf.string),
    }
    return tf.io.parse_single_example(example_proto, feature_description)


class ERA5TFRecord(Dataset):
    """
    从 TFRecord 文件读取 ERA5 数据的 PyTorch Dataset。
    每个 TFRecord 文件包含一个月的数据，每行是一个时间样本。
    """

    def __init__(self, split: str, data_dir: Path, modelname: str = 'graphcast'):
        """
        Args:
            split: "train" 或 "val"
            data_dir: TFRecord 文件所在目录
            modelname: "fourcastnet" 或 "graphcast"
        """
        assert split in ["train", "val"]
        assert modelname in ["fourcastnet", "graphcast"]

        self.split = split
        self.modelname = modelname
        self.data_dir = Path(data_dir)

        # 找到所有 tfrecord 文件
        tfrecord_files = sorted(self.data_dir.glob("*.tfrecord"))

        if len(tfrecord_files) == 0:
            raise ValueError(f"No tfrecord files found in {self.data_dir}")

        # 划分训练集和验证集（按文件划分，简单按比例）
        split_idx = int(len(tfrecord_files) * 0.8)
        if split == "train":
            self.tfrecord_files = tfrecord_files[:split_idx]
        else:
            self.tfrecord_files = tfrecord_files[split_idx:]

        # 预加载所有样本的索引（文件索引，样本索引）
        # 需要先读取每个文件的样本数
        self.samples = []
        self.file_sample_counts = []

        for file_idx, tfrecord_file in enumerate(self.tfrecord_files):
            # 统计 tfrecord 文件中的样本数
            count = sum(1 for _ in tf.data.TFRecordDataset(str(tfrecord_file)))
            self.file_sample_counts.append(count)
            for sample_idx in range(count):
                self.samples.append((file_idx, sample_idx))

        self.scaler = StandardScaler()
        scaler_path = Path("/home/wrg/OpenCastKit/data_factory/output/data/scaler.pkl")
        if not scaler_path.exists():
            scaler_path = Path("./output/data/scaler.pkl")
        self.scaler.load(scaler_path)

        if self.modelname == 'graphcast':
            self.constant_features = gg.fetch_constant_features()
        else:
            self.constant_features = None

        print(f"ERA5TFRecord initialized: split={split}, modelname={self.modelname}, "
              f"num_files={len(self.tfrecord_files)}, num_samples={len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        返回一个样本。对于 GraphCast，返回 (x, y) 元组。
        与 parquet 版本统一：返回的格式与 parquet 版本的输出一致。
        x: (2, H, W, C) - 2 个时间步的输入
        y: (1, H, W, C) - 1 个时间步的目标
        注意：DataLoader 会自动添加 batch 维度，最终变成 (batch_size, 2, H, W, C)
        """
        file_idx, sample_idx = self.samples[idx]
        tfrecord_file = self.tfrecord_files[file_idx]

        # 读取 TFRecord 文件的第 sample_idx 个样本
        dataset = tf.data.TFRecordDataset(str(tfrecord_file))

        # 跳过前面的样本，获取目标样本
        for i, raw_record in enumerate(dataset):
            if i == sample_idx:
                example = parse_tfrecord_example(raw_record)
                break

        # 提取数据
        height = int(example['height'].numpy())
        width = int(example['width'].numpy())
        channels = int(example['channels'].numpy())

        # 从 bytes 还原数组
        xt0_bytes = example['xt0'].numpy()
        xt1_bytes = example['xt1'].numpy()
        yt_bytes = example['yt'].numpy()

        xt0 = np.frombuffer(xt0_bytes, dtype=np.float32).reshape((height, width, channels))
        xt1 = np.frombuffer(xt1_bytes, dtype=np.float32).reshape((height, width, channels))
        yt = np.frombuffer(yt_bytes, dtype=np.float32).reshape((height, width, channels))

        # 处理 NaN
        xt0 = np.nan_to_num(xt0)
        xt1 = np.nan_to_num(xt1)
        yt = np.nan_to_num(yt)

        if self.modelname == 'fourcastnet':
            # FourCastNet: 去掉时间特征（最后2个通道）
            x0 = xt0[:, :, :-2]
            x1 = xt1[:, :, :-2]
            y = yt[:, :, :-2]
            return (x0, x1, y)
        else:
            # GraphCast: 与 parquet 版本完全统一
            x0 = xt0  # (H, W, C) 其中 C = 22 (20个气象特征 + 2个时间特征)
            x1 = xt1  # (H, W, C)

            # 按照 parquet 版本的方式：stack x0 和 x1 在第一个维度
            # x: (2, H, W, C) - 2 个时间步，包含所有特征
            x = np.stack([x0, x1], axis=0)  # (2, H, W, 22)

            # y: (1, H, W, C) - 1 个时间步
            # 与 parquet 版本保持一致
            y = np.expand_dims(yt, axis=0)  # (1, H, W, 22)

            return (x, y)

    def get_scaler(self):
        return self.scaler

    def loader(self, batch_size=1, shuffle=True, num_workers=0, pin_memory=False, drop_last=False):
        """返回 DataLoader"""
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last
        )


class EarthGraph(object):
    """图结构数据，和原始版本保持一致"""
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
