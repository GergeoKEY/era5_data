import ray
import dask
import numpy as np
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import xarray as xr
import pickle
from pathlib import Path
from data_factory.graph_tools import fetch_time_features
import logging
import pyarrow as pa


np.random.seed(2022)

DATADIR = './data_factory/output/rawdata/era5_6_hourly/'
DATANAMES = ['10m_u_component_of_wind', '10m_v_component_of_wind', '2m_temperature',
             'geopotential@1000', 'geopotential@50', 'geopotential@500', 'geopotential@850',
             'mean_sea_level_pressure', 'relative_humidity@500', 'relative_humidity@850',
             'surface_pressure', 'temperature@500', 'temperature@850', 'total_column_water_vapour',
             'u_component_of_wind@1000', 'u_component_of_wind@500', 'u_component_of_wind@850',
             'v_component_of_wind@1000', 'v_component_of_wind@500', 'v_component_of_wind@850',
             'total_precipitation']
DATAMAP = {
    'geopotential': 'z',
    'relative_humidity': 'r',
    'temperature': 't',
    'u_component_of_wind': 'u',
    'v_component_of_wind': 'v'
}


import numpy as np


def dataset_to_sample(raw_data, mean, std):
    tmpdata = (raw_data - mean) / std

    xt0 = tmpdata[:-2]
    xt1 = tmpdata[1:-1]
    yt = tmpdata[2:]

    return xt0, xt1, yt

# 存在差异
def load_ndf(time_scale):
    datas = []
    for file in DATANAMES:
        # 1.ERA5 文件中时间坐标叫 valid_time
        tmp = xr.open_mfdataset(f'{DATADIR}/{file}/*.nc', combine='by_coords').sel(valid_time=time_scale)
        if '@' in file:
            k, v = file.split('@')
            tmp = tmp.rename_vars({DATAMAP[k]: f'{DATAMAP[k]}@{v}'})
        datas.append(tmp)
    with dask.config.set(**{'array.slicing.split_large_chunks': False}):
        valid_data = xr.merge(datas, compat="identical", join="inner")
        # 2.坐标存在性检查
        if 'valid_time' not in valid_data.coords:
                print("Error: 'valid_time' coordinate not found in merged data.")
                return None, None, None
        # 3.打印实际时间步数,主要用于调试
        # Accessing `.values` triggers Dask computation for this coordinate.
        actual_times = valid_data['valid_time'].values 
        num_actual_steps = len(actual_times) 
        print(f"Successfully merged data. Detected {num_actual_steps} actual time steps within the specified range.")

    return valid_data

# 该函数是新增的，
# 原版直接对 raw（xarray.DataArray）做减均值、除方差、切片等操作，xarray 本身会自动处理维度名、广播，容错性高：
# Ray 版改用 raw.values（numpy.ndarray），就失去了 xarray 的“带坐标、带维度名”的智能
def ensure_3d_shape(data):
    if data.ndim == 4: 
        if data.shape[1] == 0:
            # 1.用零填充第二维度
            print(f"Warning: Data has an empty second dimension: {data.shape}. Filling with zeros.")
            filled_data = np.zeros((data.shape[0], 1, data.shape[2], data.shape[3]))
            return filled_data[:, 0, :, :]  # 移除填充后的第二维度
        elif data.shape[1] == 1:
            return data[:, 0, :, :]
        else:
            raise ValueError(f"Unexpected 4D data shape: {data.shape}. Cannot ensure 3D shape.")
    elif data.ndim == 3:
        print(f"Data shape is already 3D: {data.shape}. No changes made.")
        return data
    else:
        raise ValueError(f"Unexpected data shape: {data.shape}. Cannot ensure 3D shape.")


@ray.remote
def fetch_dataset_remote(cursor_time, output_dir):
    """
    一个 Ray 远程任务，用于处理单个（按月）数据集，并将其结果存储在 Ray 的对象存储中。
    """
    cursor_time = datetime.fromisoformat(cursor_time)
    out_dir = Path(output_dir) 

    # 确定当前月份的步数和时间范围
    step = (cursor_time.year - 1979) * 12 + (cursor_time.month - 1) + 1
    start = cursor_time.strftime('%Y-%m-%d %H:%M:%S')

    # 确保时间范围覆盖一个月，并留有一定余量，类似于原代码
    end = (cursor_time + relativedelta(months=1, hours=7)).strftime('%Y-%m-%d %H:%M:%S')
    print(f'Processing Step {step} | Time range: from {start} to {end}')

    time_scale = slice(start, end)

    # 加载 scaler.pkl
    try:
        # 确保 scaler.pkl 文件路径正确
        scaler_path = Path("./data_factory/output/data/scaler.pkl")
        if not scaler_path.exists():
            raise FileNotFoundError("scaler.pkl not found.")
        with open(scaler_path, "rb") as f:
            pkl = pickle.load(f)
            Mean = pkl["mean"]
            Std = pkl["std"]
    except FileNotFoundError:
        print(f"Error: scaler.pkl not found at {scaler_path}. Please ensure it's present.")
        return None, None, None, None
    except Exception as e:
        print(f"Error loading or processing scaler.pkl: {e}")
        return None, None, None, None

    # 加载 ERA5 数据
    try:
        valid_data = load_ndf(time_scale)
    except ValueError as e:
        print(f"Error loading NDF data for step {step}: {e}")
        return None, None, None, None 
    except Exception as e:
        print(f"An unexpected error occurred loading NDF data for step {step}: {e}")
        return None, None, None, None

    # 提取 ERA5 特征
    Xt0_list, Xt1_list, Yt_list = [], [], []
    # 确保特征列表的顺序与 Mean/Std 数组的顺序一致
    feature_names = [
        'u10', 'v10', 't2m', 'z@1000', 'z@50', 'z@500', 'z@850', 'msl',
        'r@500', 'r@850', 'sp', 't@500', 't@850', 'tcwv', 'u@1000',
        'u@500', 'u@850', 'v@1000', 'v@500', 'v@850'
    ]
    processed_features_count = 0
    for i, name in enumerate(feature_names):
        try:
            if name in valid_data:
                raw = valid_data[name]
                raw_values = ensure_3d_shape(raw.values)
                xt0, xt1, yt = dataset_to_sample(raw_values, Mean[i], Std[i])
                Xt0_list.append(xt0)
                Xt1_list.append(xt1)
                Yt_list.append(yt)
                processed_features_count += 1
            else:
                print(f"Warning: Feature '{name}' not found in the loaded data for step {step}. Skipping.")
        except ValueError as e:
            print(f"Error processing feature '{name}' (index {i}) for step {step}: {e}")
        except IndexError:
            print(f"Error: Mean/Std array index out of bounds for feature '{name}' (index {i}). Please check scaler.pkl dimensions.")
        except Exception as e:
            print(f"Error processing feature '{name}' (index {i}) for step {step}: {e}")
        

    if processed_features_count == 0: # 如果没有成功处理任何特征
        print(f"Error: No features were successfully processed for step {step}.")
        return None, None, None, None # 表示任务失败

    # 将特征列表堆叠成 NumPy 数组
    Xt0 = np.stack(Xt0_list, axis=-1)
    Xt1 = np.stack(Xt1_list, axis=-1)
    Yt = np.stack(Yt_list, axis=-1)

    # 生成时间相关特征(核心差异之一)
    time_features_list = []
    # 确定数据的时间分辨率 **时间间隔不再写死 6 小时，而是自动推断
    time_diff_hours = np.median(np.diff(valid_data['valid_time'].values.astype('datetime64[h]')))
    time_diff_hours = int(time_diff_hours / np.timedelta64(1, 'h'))  

    current_step_time = cursor_time
    for _ in range(len(valid_data['valid_time'])):
        time_features_list.append(fetch_time_features(current_step_time))
        current_step_time += timedelta(hours=time_diff_hours)

    time_features = np.asarray(time_features_list)
    min_timesteps = min(Xt0.shape[0], Xt1.shape[0], Yt.shape[0])

    if min_timesteps > 0:
    
        # 检查 Xt0, Xt1, Yt 的时间步长是否一致
        if not (Xt0.shape[0] == Xt1.shape[0] == Yt.shape[0]):
            print(f"Warning: Mismatched time steps between Xt0 ({Xt0.shape[0]}), Xt1 ({Xt1.shape[0]}), Yt ({Yt.shape[0]}). Using minimum.")
            min_ts = min(Xt0.shape[0], Xt1.shape[0], Yt.shape[0])
            Xt0 = Xt0[:min_ts]
            Xt1 = Xt1[:min_ts]
            Yt = Yt[:min_ts]
            # 确保 min_ts 足够大，以支持 time_features 的切片
            if min_ts < 3:
                print(f"Error: Minimum timesteps ({min_ts}) is too small for time feature slicing. Cannot proceed.")
                return None, None, None, None
        else:
            min_ts = Xt0.shape[0]
            if min_ts < 3:
                print(f"Error: Minimum timesteps ({min_ts}) is too small for time feature slicing. Cannot proceed.")
                return None, None, None, None
            
        Xt0_processed = np.concatenate([Xt0, time_features[:-2, :]], axis=-1)
        Xt1_processed = np.concatenate([Xt1, time_features[1:-1, :]], axis=-1)
        Yt_processed = np.concatenate([Yt, time_features[2:, :]], axis=-1)

    else:
        print(f"Error: Not enough valid timesteps ({min_ts}) for processing and feature concatenation in step {step}.")
        return None, None, None, None


    print(f"Step {step} processed successfully. Final processed shapes: Xt0={Xt0_processed.shape}, Xt1={Xt1_processed.shape}, Yt={Yt_processed.shape}\n")

    # Ray 会自动将 NumPy 数组传输到对象存储
    return Xt0_processed, Xt1_processed, Yt_processed


def dump_era5_to_ray(out_dir_path_str):
    """
    迭代时间，使用 Ray 任务获取数据集，并将结果存储起来。
    """
    start_time = datetime(2025, 11, 1, 0, 0)
    end_time = datetime(2025, 11, 3, 0, 0)

    cursor_time = start_time
    object_refs_map = {}

    print("--- Submitting Ray tasks for data fetching ---")
    while True:
        if cursor_time >= end_time:
            break

        obj_ref = fetch_dataset_remote.remote(cursor_time.isoformat(), out_dir_path_str)
        step = (cursor_time.year - 1979) * 12 + (cursor_time.month - 1) + 1
        object_refs_map[step] = obj_ref 

        cursor_time += relativedelta(months=1)

    for key in object_refs_map:
        logging.info(f"Key: {key}, ObjectRef: {object_refs_map[key]}")   

    return object_refs_map  



def generate_ray_datasets(persisted_object_refs_dict):
    """
    参数
    ----
    persisted_object_refs_dict : dict[int, ray.ObjectRef]
        - key    : step_key（通常是时间步或月份编号）
        - value  : 对应这个 step 的数据 (Xt0, Xt1, Yt) 的 Ray ObjectRef
    """
    items_for_dataset_metadata = []
    sorted_keys = sorted(persisted_object_refs_dict.keys())
    
    for key in sorted_keys:
        items_for_dataset_metadata.append({'step_key': key}) 

    metadata_dataset = ray.data.from_items(items_for_dataset_metadata)
    
    logging.info(f"Created initial Ray Dataset of {metadata_dataset.count()} metadata items.")

    # --- Step 2: 定义远程函数，它闭包捕获了 persisted_object_refs_dict ---
    def fetch_and_prepare_data_remote(item_dict): 
        step_key = item_dict.get('step_key')
        
        try:
            obj_ref = persisted_object_refs_dict[step_key]

            result_tuple = ray.get(obj_ref)
            xt0_np, xt1_np, yt_np = result_tuple
            
            # 确保类型是 float32
            xt0_typed = xt0_np.astype(np.float32) if not np.issubdtype(xt0_np.dtype, np.floating) else xt0_np
            xt1_typed = xt1_np.astype(np.float32) if not np.issubdtype(xt1_np.dtype, np.floating) else xt1_np
            yt_typed = yt_np.astype(np.float32) if not np.issubdtype(yt_np.dtype, np.floating) else yt_np

            return {
                'xt0': xt0_typed,
                'xt1': xt1_typed,
                "yt": yt_typed
            }
        except Exception as e:
            logging.error(f"Error during fetch_and_prepare_data_remote for step {step_key} (Object Ref: {obj_ref}): {e}")
            return {'step_key': step_key, 'error': str(e)}

    fetched_data_dataset = metadata_dataset.map(
        fetch_and_prepare_data_remote, 
    )
    
    return fetched_data_dataset, fetched_data_dataset



# if __name__ == "__main__":
#     # --- Ray 初始化 ---
#     try:
#         ray.init(ignore_reinit_error=True, logging_level="INFO")
#         print("Ray initialized successfully.")
#     except Exception as e:
#         print(f"Error initializing Ray: {e}")
#         exit()

#     # --- 准备工作：创建必要的目录和模拟文件 ---
#     output_dir_for_ray = Path("./output/ray_data")
#     output_dir_for_ray.mkdir(exist_ok=True, parents=True) # 确保输出目录存在


#     # --- 主执行流程 ---
#     print("\n--- Starting data dumping to Ray object store ---")
#     # 调用函数，处理所有月份的数据，并将其引用保存到 ray_object_refs.pkl
#     saved_object_refs_map = dump_era5_to_ray(output_dir_for_ray)

#     object_refs_file = output_dir_for_ray / "ray_object_refs.pkl"



#     # --- 使用 Ray Dataset 进行数据加载和划分 ---
#     print("\n--- Data dumping complete. Now generating Ray Datasets from object store ---")
#     all_ray_ds = None 
#     try:
#         all_fetched_ds = generate_ray_datasets(object_refs_file , split_ratio=0.8) 
#         if all_fetched_ds[0] is None: 
#             logging.error("Failed to load any data. Exiting.")
#             ray.shutdown()
#             exit()

#         full_train_ds, full_test_ds = all_fetched_ds

#         logging.info(f"Full Ray Datasets created: Train={full_train_ds.count()}, Test={full_test_ds.count()}")
#         train_fc_ray_ds = full_train_ds.filter(lambda record: record['step_key'])
#         test_fc_ray_ds = full_test_ds.filter(lambda record: record['step_key'])
        
#         train_gc_ray_ds = full_train_ds.filter(lambda record: record['step_key'])
#         test_gc_ray_ds = full_test_ds.filter(lambda record: record['step_key'])
        
#         logging.info(f"Filtered datasets: FC Train={train_fc_ray_ds.count()}, FC Test={test_fc_ray_ds.count()}, GC Train={train_gc_ray_ds.count()}, GC Test={test_gc_ray_ds.count()}")

#     except Exception as e:
#         logging.error(f"Error during data loading and splitting: {e}")
#         ray.shutdown()
#         exit()

#     # --- Ray 关闭 ---
#     ray.shutdown()
#     print("\nRay shutdown complete.")