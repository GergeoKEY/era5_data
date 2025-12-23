import dask
import numpy as np
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import xarray as xr
import pickle
from pathlib import Path
import logging
import tensorflow as tf

from graph_tools import fetch_time_features

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")

np.random.seed(2022)

# ----------------- 路径和变量定义 -----------------
DATADIR = '/home/wrg/OpenCastKit/data_factory/output/rawdata/era5_6_hourly/'
SCALER_PATH = Path("/home/wrg/OpenCastKit/data_factory/output/data/scaler.pkl")

DATANAMES = [
    '10m_u_component_of_wind', '10m_v_component_of_wind', '2m_temperature',
    'geopotential@1000', 'geopotential@50', 'geopotential@500', 'geopotential@850',
    'mean_sea_level_pressure', 'relative_humidity@500', 'relative_humidity@850',
    'surface_pressure', 'temperature@500', 'temperature@850', 'total_column_water_vapour',
    'u_component_of_wind@1000', 'u_component_of_wind@500', 'u_component_of_wind@850',
    'v_component_of_wind@1000', 'v_component_of_wind@500', 'v_component_of_wind@850',
    'total_precipitation'
]

DATAMAP = {
    'geopotential': 'z',
    'relative_humidity': 'r',
    'temperature': 't',
    'u_component_of_wind': 'u',
    'v_component_of_wind': 'v'
}

# 对应 scaler.pkl 里 mean/std 的顺序（20 个，不含 total_precipitation）
FEATURE_NAMES = [
    'u10', 'v10', 't2m',
    'z@1000', 'z@50', 'z@500', 'z@850',
    'msl',
    'r@500', 'r@850',
    'sp',
    't@500', 't@850',
    'tcwv',
    'u@1000', 'u@500', 'u@850',
    'v@1000', 'v@500', 'v@850'
]


# ----------------- 工具函数 -----------------
def dataset_to_sample(raw_data, mean, std):
    """和原版相同，把时序做成 (xt0, xt1, yt)"""
    tmpdata = (raw_data - mean) / std

    xt0 = tmpdata[:-2]
    xt1 = tmpdata[1:-1]
    yt = tmpdata[2:]

    return xt0, xt1, yt


def ensure_3d_shape(data: np.ndarray) -> np.ndarray:
    """
    处理 xarray DataArray 的 .values，确保是 (time, lat, lon) 形状。
    针对之前的 (76, 0, 721, 1440) 这种，直接用 0 填充，不再抛异常。
    """
    if data.ndim == 4:
        # (time, level, lat, lon)
        if data.shape[1] == 0:
            logging.warning(f"Data has empty second dimension: {data.shape}. Filling with zeros.")
            # 用 0 填成一层，再 squeeze 掉 level 维
            filled = np.zeros((data.shape[0], 1, data.shape[2], data.shape[3]), dtype=data.dtype)
            return filled[:, 0, :, :]  # (time, lat, lon)
        elif data.shape[1] == 1:
            return data[:, 0, :, :]
        else:
            raise ValueError(f"Unexpected 4D data shape: {data.shape}. Cannot ensure 3D shape.")
    elif data.ndim == 3:
        # 已经是 (time, lat, lon)
        return data
    else:
        raise ValueError(f"Unexpected data shape: {data.shape}. Cannot ensure 3D shape.")


def load_ndf(time_scale):
    """
    按照给定时间范围，从所有变量的 nc 文件中读数据，并 merge 在一起。
    注意这里使用 'valid_time' 这个坐标，和ray 版一致。
    """
    datas = []
    for file in DATANAMES:
        path_pattern = f'{DATADIR}/{file}/*.nc'
        logging.info(f"Opening dataset: {path_pattern}")
        tmp = xr.open_mfdataset(path_pattern, combine='by_coords').sel(valid_time=time_scale)

        if '@' in file:
            k, v = file.split('@')
            tmp = tmp.rename_vars({DATAMAP[k]: f'{DATAMAP[k]}@{v}'})

        datas.append(tmp)

    with dask.config.set(**{'array.slicing.split_large_chunks': False}):
        valid_data = xr.merge(datas, compat="identical", join="inner")

    if 'valid_time' not in valid_data.coords:
        raise ValueError("Error: 'valid_time' coordinate not found in merged data.")

    actual_times = valid_data['valid_time'].values
    num_actual_steps = len(actual_times)
    logging.info(f"Merged data successfully. Detected {num_actual_steps} valid_time steps in range.")

    return valid_data


def _bytes_feature(value):
    """返回一个 bytes_list Feature"""
    if isinstance(value, type(tf.constant(0))):
        value = value.numpy()
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _int64_feature(value):
    """返回一个 int64_list Feature"""
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def serialize_example(step: int, sample_idx: int, height: int, width: int, channels: int,
                     xt0: np.ndarray, xt1: np.ndarray, yt: np.ndarray):
    """
    将单个样本序列化为 TFRecord Example
    """
    # 将 numpy 数组转换为 float32 bytes
    xt0_bytes = xt0.astype(np.float32).tobytes()
    xt1_bytes = xt1.astype(np.float32).tobytes()
    yt_bytes = yt.astype(np.float32).tobytes()

    feature = {
        'step': _int64_feature(step),
        'sample_idx': _int64_feature(sample_idx),
        'height': _int64_feature(height),
        'width': _int64_feature(width),
        'channels': _int64_feature(channels),
        'xt0': _bytes_feature(xt0_bytes),
        'xt1': _bytes_feature(xt1_bytes),
        'yt': _bytes_feature(yt_bytes),
    }

    example_proto = tf.train.Example(features=tf.train.Features(feature=feature))
    return example_proto.SerializeToString()


def write_tfrecord_per_month(step: int,
                             Xt0: np.ndarray,
                             Xt1: np.ndarray,
                             Yt: np.ndarray,
                             out_file: Path):
    """
    把一个月的数据写成一个 TFRecord 文件：
    - 每一行是一个时间样本
    - 包含：step, sample_idx, height, width, channels, xt0, xt1, yt
    """
    n_sample, H, W, C = Xt0.shape
    logging.info(
        f"Writing TFRecord for step={step} with "
        f"{n_sample} samples, H={H}, W={W}, C={C} -> {out_file}"
    )

    with tf.io.TFRecordWriter(str(out_file)) as writer:
        for i in range(n_sample):
            example = serialize_example(
                step=step,
                sample_idx=i,
                height=H,
                width=W,
                channels=C,
                xt0=Xt0[i],
                xt1=Xt1[i],
                yt=Yt[i]
            )
            writer.write(example)

    logging.info(f"TFRecord file written: {out_file}")


# ----------------- 主处理逻辑（单月） -----------------
def fetch_dataset_to_tfrecord(cursor_time: datetime, out_dir: Path):
    """
    处理某一个月的数据：
    1. 裁剪时间范围
    2. 加载 nc 数据并 merge
    3. 做标准化 + (xt0, xt1, yt) 构造
    4. 拼接时间特征
    5. 写成 tfrecord 文件
    """
    # 计算 step（和原版一致）
    step = (cursor_time.year - 1979) * 12 + (cursor_time.month - 1) + 1
    start = cursor_time.strftime('%Y-%m-%d %H:%M:%S')
    # 和原版一样，多给 7 小时
    end_dt = cursor_time + relativedelta(months=1, hours=7)
    end = end_dt.strftime('%Y-%m-%d %H:%M:%S')

    logging.info(f"Step {step} | from {start} to {end}")
    time_scale = slice(start, end)

    # 1. 加载 scaler.pkl
    if not SCALER_PATH.exists():
        logging.error(f"scaler.pkl not found at {SCALER_PATH}")
        return

    with open(SCALER_PATH, "rb") as f:
        pkl = pickle.load(f)
        Mean = pkl["mean"]
        Std = pkl["std"]

    # 2. 加载 ERA5 数据
    try:
        valid_data = load_ndf(time_scale)
    except Exception as e:
        logging.error(f"Error loading ERA5 data for step {step}: {e}")
        return

    # 3. 特征 -> (xt0, xt1, yt)
    Xt0_list, Xt1_list, Yt_list = [], [], []
    processed_features_count = 0

    for i, name in enumerate(FEATURE_NAMES):
        try:
            if name in valid_data:
                raw = valid_data[name]
                raw_values = ensure_3d_shape(raw.values)  # 处理 (time, level, lat, lon) 情况
                xt0, xt1, yt = dataset_to_sample(raw_values, Mean[i], Std[i])
                Xt0_list.append(xt0)
                Xt1_list.append(xt1)
                Yt_list.append(yt)
                processed_features_count += 1
            else:
                logging.warning(f"Feature '{name}' not found in data for step {step}, skip.")
        except Exception as e:
            logging.error(f"Error processing feature '{name}' (index {i}) for step {step}: {e}")

    if processed_features_count == 0:
        logging.error(f"No features were successfully processed for step {step}.")
        return

    Xt0 = np.stack(Xt0_list, axis=-1)  # (T-2, H, W, C_feature)
    Xt1 = np.stack(Xt1_list, axis=-1)
    Yt = np.stack(Yt_list, axis=-1)

    # 4. 生成时间特征（参考 ray 版本，自动推断时间间隔）
    time_features_list = []
    # 确定数据的时间分辨率（自动推断，不写死 6 小时）
    time_diff_hours = np.median(np.diff(valid_data['valid_time'].values.astype('datetime64[h]')))
    time_diff_hours = int(time_diff_hours / np.timedelta64(1, 'h'))

    current_step_time = cursor_time
    for _ in range(len(valid_data['valid_time'])):
        time_features_list.append(fetch_time_features(current_step_time))
        current_step_time += timedelta(hours=time_diff_hours)

    time_features = np.asarray(time_features_list)  # (T, 721, 1440, 2)

    # 检查时序长度（参考 ray 版本）
    min_timesteps = min(Xt0.shape[0], Xt1.shape[0], Yt.shape[0])

    if min_timesteps > 0:
        # 检查 Xt0, Xt1, Yt 的时间步长是否一致
        if not (Xt0.shape[0] == Xt1.shape[0] == Yt.shape[0]):
            logging.warning(
                f"Mismatched time steps between Xt0 ({Xt0.shape[0]}), "
                f"Xt1 ({Xt1.shape[0]}), Yt ({Yt.shape[0]}). Using minimum."
            )
            min_ts = min(Xt0.shape[0], Xt1.shape[0], Yt.shape[0])
            Xt0 = Xt0[:min_ts]
            Xt1 = Xt1[:min_ts]
            Yt = Yt[:min_ts]
        else:
            min_ts = Xt0.shape[0]

        if min_ts < 3:
            logging.error(
                f"Minimum timesteps ({min_ts}) is too small for time feature slicing. Cannot proceed."
            )
            return

        # 拼接时间特征（参考 ray 版本，使用 [:-2, :] 确保维度正确）
        # time_features 形状: (T, 721, 1440, 2)
        # Xt0 形状: (T-2, 721, 1440, 20)
        Xt0_processed = np.concatenate([Xt0, time_features[:-2]], axis=-1)
        Xt1_processed = np.concatenate([Xt1, time_features[1:-1]], axis=-1)
        Yt_processed = np.concatenate([Yt, time_features[2:]], axis=-1)
    else:
        logging.error(f"Not enough valid timesteps ({min_timesteps}) for processing.")
        return

    logging.info(
        f"Step {step} processed. Shapes: "
        f"Xt0={Xt0_processed.shape}, Xt1={Xt1_processed.shape}, Yt={Yt_processed.shape}"
    )

    # 5. 写成 tfrecord 文件（每 step 一个大文件）
    out_file = out_dir / f"{step:03d}.tfrecord"
    write_tfrecord_per_month(step, Xt0_processed, Xt1_processed, Yt_processed, out_file)


# ----------------- 批量处理 -----------------
def dump_era5_to_tfrecord(out_dir: Path):
    out_dir.mkdir(exist_ok=True, parents=True)

    # 这里的时间范围按需改：

    # start_time = datetime(1979, 1, 1, 0, 0)
    # end_time = datetime(2023, 2, 1, 0, 0)

    # 修改
    start_time = datetime(2025, 11, 1, 0, 0)
    end_time = datetime(2025, 12, 1, 0, 0)

    cursor_time = start_time
    while cursor_time < end_time:
        try:
            fetch_dataset_to_tfrecord(cursor_time, out_dir)
        except Exception as e:
            logging.error(f"Error processing month {cursor_time.strftime('%Y-%m')}: {e}")
        cursor_time += relativedelta(months=1)


if __name__ == "__main__":
    out_dir = Path("/home/wrg/OpenCastKit/data_factory/output/data_tfrecord")  # 可以按需修改输出目录
    dump_era5_to_tfrecord(out_dir)
