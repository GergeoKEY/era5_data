from unittest import result
import ray
import ray.data
from ray.data import Dataset
import pickle
from pathlib import Path
import numpy as np
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import os
import logging 
from data_factory.convert_era5_hourly_ray import dump_era5_to_ray, generate_ray_datasets
import pyarrow
# from torch_geometric.data import Data
import data_factory.graph_tools as gg
import torch
from torch_geometric.data import Data

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')



class StandardScaler:
    def __init__(self):
        self.mean = 0.0
        self.std = 1.0

    def load(self, scaler_dir):
        with open(scaler_dir, "rb") as f:
            pkl = pickle.load(f)
            self.mean = pkl["mean"]
            self.std = pkl["std"]

    def inverse_transform(self, data, index):
        """
        这里怪怪的，实现的是“标准化”，而不是“逆变换”？相比原版多了个index参数
        """
        if index >= len(self.mean["mean"]):
            logging.warning(f"Scaler index {index} out of bounds.")
            return data
        return (data - self.mean["mean"][index]) / self.std["std"][index]


class ERA5RayDataset:

    def __init__(self, ray_dataset: Dataset, split: str, modelname: str = 'fourcastnet'):
        # 和原版区别：不再直接读取文件，外部传进来一个已经构造好的ray.data.Dataset(之前的generate_ray_datasets()构造的)
        self.ray_dataset = ray_dataset
        self.split = split
        self.modelname = modelname
        self.num_samples = 0
        # count_result = self.ray_dataset.count()
        
        # # 检查 count_result 的类型和内容
        # if isinstance(count_result, tuple) and len(count_result) == 1 and isinstance(count_result[0], int):
        #     self.num_samples = count_result[0]
        #     logging.info(f"Dataset split '{split}' has {self.num_samples} samples.")
         

        self.scaler = StandardScaler()
        try:
            self.scaler.load("./data_factory/output/data/scaler.pkl")
        except FileNotFoundError:
            logging.error("Scaler file './data_factory/output/data/scaler.pkl' not found. Please ensure it exists.")
  

        if self.modelname == 'graphcast':
            self.constant_features = gg.fetch_constant_features()
            logging.info("Loaded constant features for GraphCast.")
        else:
            self.constant_features = None

        logging.info(f"ERA5RayDataset initialized for split '{split}' with {self.num_samples} samples.")

    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return self.num_samples

    def get_ray_dataset(self) -> Dataset:
        """Returns the underlying Ray Dataset."""
        return self.ray_dataset

    def get_scaler(self):
        """Returns the loaded scaler."""
        return self.scaler

    def get_constant_features(self):
        """Returns any loaded constant features."""
        return self.constant_features
    
    def _preprocess_graphcast_batch(self, batch_dict):
        """
        修复版：对单个文件内的 56 个时间步进行滑动窗口，生成 54 个样本。
        """
        # 将 pyarrow.Table 转换为 Pandas DataFrame
        if isinstance(batch_dict, pyarrow.Table):
            batch_dict = batch_dict.to_pandas()
        
        processed_data = {
            "x": [],
            "y": []
        }
        
        # batch_dict['xt0'] 的长度通常是读取的文件数（行数）。
        # 如果 Ray 读取了 1 个文件，这里 len 就是 1。
        for i in range(len(batch_dict['xt0'])):
            record = {key: batch_dict[key].iloc[i] for key in batch_dict}
            
            # 1. 提取原始数据 (Shape: Time=56, Lat, Lon, Vars)
            # 假设 dump 阶段已经处理好了特征拼接(气象+时间)
            raw_x0 = np.array(record['xt0']) 
            raw_x1 = np.array(record['xt1'])
            raw_y  = np.array(record['yt'])
            
            # 2. 执行滑动窗口切片
            # 逻辑：我们要利用文件里的每一个合法的时间窗口
            # 根据您的逻辑：
            # xt0 (t-2): 取 0 到 N-2
            # xt1 (t-1): 取 1 到 N-1
            # yt  (t)  : 取 2 到 N
            
            # 确保维度对齐，取最小公倍数长度
            # 通常这三个 raw 数组长度应该是一样的 (比如 56)
            
            # 准备切片数组 (这些操作是 View 操作，不耗内存)
            slice_xt0 = raw_x0[:-2]   # Index: 0 .. 53
            slice_xt1 = raw_x1[1:-1]  # Index: 1 .. 54
            slice_yt  = raw_y[2:]     # Index: 2 .. 55
            
            num_samples = len(slice_yt) # 应该是 54
            
            # 3. 遍历生成的切片，将每一个时间步都作为一个样本加入
            for k in range(num_samples):
                # 获取当前窗口的数据
                # feat_t_minus_2
                curr_xt0 = slice_xt0[k] #三维
                # feat_t_minus_1
                curr_xt1 = slice_xt1[k]
                # target_t
                curr_yt  = slice_yt[k]
                
                # 堆叠 Input: (2, Lat, Lon, Vars)
                # axis=0 表示在第一个维度堆叠，形成时间序列输入
                x_sample = np.stack([curr_xt0, curr_xt1], axis=0)
                
                # 调整 Output: (1, Lat, Lon, Vars)
                y_sample = np.expand_dims(curr_yt, axis=0)
                
                processed_data["x"].append(x_sample.astype(np.float32))
                processed_data["y"].append(y_sample.astype(np.float32))

        # 打印日志验证：现在应该看到 Input 1 rows -> Output 54 samples
        # logging.info(f"Processed batch: Input {len(batch_dict['xt0'])} files -> Output {len(processed_data['x'])} samples")

        if not processed_data["x"]:
            return {"x": np.array([]), "y": np.array([])}
        
        # 4. 返回大批次数据
        # Ray Data 会自动将这些 List 里的 numpy array 展平，分发给 iter_batches
        result = {
            "x": np.stack(processed_data["x"], axis=0),#5维
            "y": np.stack(processed_data["y"], axis=0)
        }
        
        return result
    

    def preprocessed_dataset(self, batch_size: int = 1, num_workers: int = 0):
        logging.info(f"Applying preprocessing transformations (model: {self.modelname}) with batch_size={batch_size}, num_workers={num_workers}...")

        # Choose the preprocessing function based on modelname
        if self.modelname == 'fourcastnet':
            preprocess_fn = self._preprocess_fourcastnet_batch
            logging.info("Using FourCastNet preprocessing.")
        elif self.modelname == 'graphcast':
            preprocess_fn = self._preprocess_graphcast_batch
            logging.info("Using GraphCast preprocessing.")
        else:
            raise ValueError(f"Unsupported modelname: {self.modelname}")

        # Apply the chosen preprocessing function
        return self.ray_dataset.map_batches(
            preprocess_fn,
            batch_format=None
        )
                

    def __iter__(self):
        logging.info("Starting iteration over Ray Dataset batches...")
        return self.ray_dataset.iter_batches(
            batch_size=1, 
        )

    def shuffle(self, seed=None, shuffle_buffer_size=1000):
        logging.info(f"Shuffling dataset with seed={seed}, buffer_size={shuffle_buffer_size}.")
        return self.ray_dataset.random_shuffle(seed=seed, shuffle_buffer_size=shuffle_buffer_size)



class EarthGraph(object):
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

# --- Main execution block ---
if __name__ == "__main__":
    # --- Ray 初始化 ---
    try:
        ray.init(ignore_reinit_error=True, logging_level="INFO")
        print("Ray initialized successfully.")
    except Exception as e:
        print(f"Error initializing Ray: {e}")
        exit()

    # --- 准备工作：创建必要的目录和模拟文件 ---
    output_dir_for_ray = Path("./output/ray_data")
    output_dir_for_ray.mkdir(exist_ok=True, parents=True) # 确保输出目录存在


    # --- 主执行流程 ---
    print("\n--- Starting data dumping to Ray object store ---")
    # 调用函数，处理所有月份的数据，并将其引用保存到 ray_object_refs.pkl
    saved_object_refs_map = dump_era5_to_ray(output_dir_for_ray)
    for key in saved_object_refs_map:
        logging.info(f"Key: {key}, ObjectRef: {saved_object_refs_map[key]}")    

    object_refs_file = output_dir_for_ray / "ray_object_refs.pkl"


    # --- 使用 Ray Dataset 进行数据加载和划分 ---
    print("\n--- Data dumping complete. Now generating Ray Datasets from object store ---")
    all_ray_ds = None 
    try:
        all_fetched_ds = generate_ray_datasets(saved_object_refs_map) 
        if all_fetched_ds[0] is None: 
            logging.error("Failed to load any data. Exiting.")
            ray.shutdown()
            exit()

    except Exception as e:
        logging.error(f"Error during data loading and splitting: {e}")
        ray.shutdown()
        exit()

    # --- 4. Initialize ERA5RayDataset instances ---
    print("\n--- Initializing ERA5RayDataset instances ---")
    full_train_ds, full_test_ds = all_fetched_ds
    
    # # For FourCastNet training data handler
    # train_fc_data_handler = ERA5RayDataset(ray_dataset=train_fc_ray_ds, split="train", modelname="fourcastnet")
    # # For FourCastNet validation data handler
    # val_fc_data_handler = ERA5RayDataset(ray_dataset=test_fc_ray_ds, split="val", modelname="fourcastnet")

    # For GraphCast training data handler
    train_gc_data_handler = ERA5RayDataset(ray_dataset=full_train_ds, split="train", modelname="graphcast")
    # For GraphCast validation data handler
    # val_gc_data_handler = ERA5RayDataset(ray_dataset=full_test_ds, split="val", modelname="graphcast")

    # print(f"\nInitialized FourCastNet handlers: Train={len(train_fc_data_handler)}, Val={len(val_fc_data_handler)}")
    #print(f"Initialized GraphCast handlers: Train={len(train_gc_data_handler)}")

    # --- 5. Preprocess the data using map_batches ---
    # Set batch_size and num_workers for preprocessing.
    preprocessing_batch_size = 2
    preprocessing_num_workers = 2
    
    # print(f"\n--- Preprocessing FourCastNet training data ({preprocessing_batch_size=}, {preprocessing_num_workers=}) ---")
    # processed_train_fc_ds = train_fc_data_handler.preprocessed_dataset(
    #     batch_size=preprocessing_batch_size, num_workers=preprocessing_num_workers
    # )
    
    # print(f"\n--- Preprocessing FourCastNet validation data ({preprocessing_batch_size=}, {preprocessing_num_workers=}) ---")
    # processed_val_fc_ds = val_fc_data_handler.preprocessed_dataset(
    #     batch_size=preprocessing_batch_size, num_workers=preprocessing_num_workers
    # )
    
    print(f"\n--- Preprocessing GraphCast training data ({preprocessing_batch_size=}, {preprocessing_num_workers=}) ---")
    processed_train_gc_ds = train_gc_data_handler.preprocessed_dataset(
        batch_size=preprocessing_batch_size, num_workers=preprocessing_num_workers
    )
    
    # print(f"\n--- Preprocessing GraphCast validation data ({preprocessing_batch_size=}, {preprocessing_num_workers=}) ---")
    # processed_val_gc_ds = val_gc_data_handler.preprocessed_dataset(
    #     batch_size=preprocessing_batch_size, num_workers=preprocessing_num_workers
    # )

    # # --- 6. Demonstrate Data Iteration and Usage ---
    print("\n--- Demonstrating iteration over preprocessed Ray Datasets ---")

    # # --- FourCastNet Example ---
    # logging.info("\n--- FourCastNet Training Data Iteration ---")
    # # For training, we shuffle the dataset and then iterate.
    # # We can shuffle the entire processed dataset once before iteration.
    # # If epoch-level shuffling is needed, do it inside the training loop.
    # shuffled_train_fc_ds = processed_train_fc_ds.random_shuffle(seed=42) # Shuffle once for this run

    # fc_train_iter = shuffled_train_fc_ds.iter_batches(batch_size=4, num_workers=2, shuffle=False) # Shuffle is already done at dataset level
    # fc_batch_count = 0
    # try:
    #     for batch in fc_train_iter:
    #         fc_batch_count += 1
    #         logging.info(f"FC Train Batch {fc_batch_count}: xt0={batch['xt0'].shape}, xt1={batch['xt1'].shape}, yt={batch['yt'].shape}")
            
    #         # --- Example: Use data for training ---
    #         # Assuming you have a PyTorch model and training loop
    #         # inputs_x0 = torch.from_numpy(batch['xt0']).to(device)
    #         # inputs_x1 = torch.from_numpy(batch['xt1']).to(device)
    #         # targets_y = torch.from_numpy(batch['yt']).to(device)
    #         # ... your training step ...
            
    #         if fc_batch_count >= 3: break # Limit for demonstration
    # except Exception as e:
    #     logging.error(f"Error during FC training iteration: {e}")
    # if fc_batch_count == 0: logging.warning("No FC training batches were iterated.")

    # logging.info("\n--- FourCastNet Validation Data Iteration ---")
    # val_fc_iter = processed_val_fc_ds.iter_batches(batch_size=4, num_workers=1, shuffle=False)
    # val_fc_batch_count = 0
    # try:
    #     for batch in val_fc_iter:
    #         val_fc_batch_count += 1
    #         logging.info(f"FC Val Batch {val_fc_batch_count}: xt0={batch['xt0'].shape}, xt1={batch['xt1'].shape}, yt={batch['yt'].shape}")
    #         # --- Example: Use data for validation ---
    #         # ... your validation step ...
    #         if val_fc_batch_count >= 2: break # Limit for demonstration
    # except Exception as e:
    #     logging.error(f"Error during FC validation iteration: {e}")
    # if val_fc_batch_count == 0: logging.warning("No FC validation batches were iterated.")

    # --- GraphCast Example ---
    logging.info("\n--- GraphCast Training Data Iteration ---")
    shuffled_train_gc_ds = processed_train_gc_ds.random_shuffle(seed=43) # Different seed for GC
    gc_train_iter = shuffled_train_gc_ds.iter_batches(batch_size=4)
    gc_batch_count = 0
    try:
        for batch in gc_train_iter:
            gc_batch_count += 1
            logging.info(f"GC Train Batch {gc_batch_count}: x={batch['x'].shape}, y={batch['y'].shape}")
            
    except Exception as e:
        logging.error(f"Error during GC training iteration: {e}")
    if gc_batch_count == 0: logging.warning("No GC training batches were iterated.")

    # logging.info("\n--- GraphCast Validation Data Iteration ---")
    # val_gc_iter = processed_val_gc_ds.iter_batches(batch_size=4, num_workers=1, shuffle=False)
    # val_gc_batch_count = 0
    # try:
    #     for batch in val_gc_iter:
    #         val_gc_batch_count += 1
    #         logging.info(f"GC Val Batch {val_gc_batch_count}: x={batch['x'].shape}, y={batch['y'].shape}")
    #         # --- Example: Use data for validation ---
    #         # ... your validation step ...
    #         if val_gc_batch_count >= 1: break # Limit for demonstration
    # except Exception as e:
    #     logging.error(f"Error during GC validation iteration: {e}")
    # if val_gc_batch_count == 0: logging.warning("No GC validation batches were iterated.")

    # --- Cleanup ---
    logging.info("All demonstrations complete. Shutting down Ray.")
    ray.shutdown()
    logging.info("Ray shut down.")

