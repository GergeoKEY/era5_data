import dask
import numpy as np
from datetime import datetime
from dateutil.relativedelta import relativedelta
import xarray as xr
import pickle
from pathlib import Path
import logging

import pyarrow as pa
import pyarrow.parquet as pq

from graph_tools import fetch_time_features

np.random.seed(2022)

# --- 路径 & 变量名配置（沿用你 ray 版本的配置） ---
# DATADIR = './data_factory/output/rawdata/era5_6_hourly/'
DATADIR = '/home/wrg/OpenCastKit/data_factory/output/rawdata/era5_6_hourly'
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

# SCALER_PATH = Path("./data_factory/output/data/scaler.pkl")
SCALER_PATH = Path("/home/wrg/OpenCastKit/data_factory/output/data/scaler.pkl")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# ---------------------- 基础函数 ----------------------
def dataset_to_sample(raw_data: np.ndarray, mean: float, std: float):
    """
    raw_data: 形状 (T, H, W) 的 ndarray
    返回:
        xt0, xt1, yt: 形状均为 (T-2, H, W)
    """
    tmpdata = (raw_data - mean) / std

    xt0 = tmpdata[:-2]
    xt1 = tmpdata[1:-1]
    yt = tmpdata[2:]

    return xt0, xt1, yt


def load_ndf(time_scale):
    """
    按给定时间范围加载所有变量，并在 valid_time 上对齐合并。
    """
    datas = []
    for file in DATANAMES:
        ds = xr.open_mfdataset(
            f'{DATADIR}/{file}/*.nc',
            combine='by_coords'
        ).sel(valid_time=time_scale)

        if '@' in file:
            k, v = file.split('@')
            ds = ds.rename_vars({DATAMAP[k]: f'{DATAMAP[k]}@{v}'})
        datas.append(ds)

    with dask.config.set(**{'array.slicing.split_large_chunks': False}):
        valid_data = xr.merge(datas, compat="identical", join="inner")

    if 'valid_time' not in valid_data.coords:
        raise ValueError("'valid_time' coordinate not found in merged ERA5 data.")

    return valid_data

def ensure_3d_shape(data: np.ndarray) -> np.ndarray:
    """
    确保返回 (T, H, W) 形状的 3 维数组。
    - 常见情况：4D (T, 1, H, W) → 去掉第 2 维
    - 特殊情况：4D (T, 0, H, W) → 用 0 填充一层，然后去掉第 2 维
    """
    if data.ndim == 4:
        if data.shape[1] == 0:
            # 用 0 填充第二维，和 Ray 版本保持一致
            logging.warning(
                f"Data has empty second dimension: {data.shape}. "
                f"Filling with zeros and squeezing."
            )
            filled = np.zeros(
                (data.shape[0], 1, data.shape[2], data.shape[3]),
                dtype=data.dtype
            )
            return filled[:, 0, :, :]  # (T, H, W)
        elif data.shape[1] == 1:
            return data[:, 0, :, :]      # (T, H, W)
        else:
            raise ValueError(f"Unexpected 4D data shape: {data.shape}. Cannot ensure 3D shape.")
    elif data.ndim == 3:
        logging.debug(f"Data shape is already 3D: {data.shape}")
        return data
    else:
        raise ValueError(f"Unexpected data shape: {data.shape}. Need 3D or 4D.")


def write_month_parquet(step: int,
                        Xt0: np.ndarray,
                        Xt1: np.ndarray,
                        Yt: np.ndarray,
                        out_file: Path):
    """
    把一个月份的 (Xt0, Xt1, Yt) 写成一个 Parquet 文件。

    Xt0 / Xt1 / Yt 形状: (N, H, W, C)
    每一行一个样本，将 (H, W, C) 展平成一维向量存到 FixedSizeList<float32> 中。
    """
    assert Xt0.shape == Xt1.shape == Yt.shape, \
        f"Xt0, Xt1, Yt shapes mismatch: {Xt0.shape}, {Xt1.shape}, {Yt.shape}"

    N, H, W, C = Xt0.shape
    flat_dim = H * W * C

    logging.info(
        f"Writing step {step} to {out_file.name}, "
        f"samples={N}, H={H}, W={W}, C={C}, flat_dim={flat_dim}"
    )

    Xt0 = Xt0.astype(np.float32)
    Xt1 = Xt1.astype(np.float32)
    Yt = Yt.astype(np.float32)

    xt0_flat = Xt0.reshape(-1)
    xt1_flat = Xt1.reshape(-1)
    yt_flat = Yt.reshape(-1)

    xt0_arr = pa.FixedSizeListArray.from_arrays(
        pa.array(xt0_flat), list_size=flat_dim
    )
    xt1_arr = pa.FixedSizeListArray.from_arrays(
        pa.array(xt1_flat), list_size=flat_dim
    )
    yt_arr = pa.FixedSizeListArray.from_arrays(
        pa.array(yt_flat), list_size=flat_dim
    )

    step_arr = pa.array([step] * N, type=pa.int32())
    sample_idx_arr = pa.array(np.arange(N, dtype=np.int32))

    table = pa.Table.from_arrays(
        [step_arr, sample_idx_arr, xt0_arr, xt1_arr, yt_arr],
        names=['step', 'sample_idx', 'xt0', 'xt1', 'yt']
    )

    # 把空间维度信息写到 schema metadata 里，方便之后还原形状
    metadata = {
        b"n_lat": str(H).encode(),
        b"n_lon": str(W).encode(),
        b"n_feat": str(C).encode(),
        b"flat_dim": str(flat_dim).encode()
    }
    schema = table.schema.with_metadata(metadata)
    table = table.cast(target_schema=schema)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_file)
    logging.info(f"Step {step} written to {out_file}")


# ---------------------- 主处理逻辑 ----------------------
def fetch_dataset(cursor_time: datetime, out_dir: Path):
    """
    处理一个月份的数据：
      - 加载 ERA5
      - 做标准化&生成 (Xt0, Xt1, Yt)
      - 拼接时间特征
      - 写出一个 step 对应的 parquet 文件
    """
    # 月份序号（跟官方代码一致）
    step = (cursor_time.year - 1979) * 12 + (cursor_time.month - 1) + 1

    start = cursor_time.strftime('%Y-%m-%d %H:%M:%S')
    end_dt = cursor_time + relativedelta(months=1, hours=7)
    end = end_dt.strftime('%Y-%m-%d %H:%M:%S')

    logging.info(f"Step {step} | from {start} to {end}")
    time_scale = slice(start, end)

    # 加载 scaler.pkl
    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"Scaler file not found at {SCALER_PATH}")
    with open(SCALER_PATH, "rb") as f:
        pkl = pickle.load(f)
        Mean = pkl["mean"]
        Std = pkl["std"]

    # 加载 ERA5 数据
    valid_data = load_ndf(time_scale)

    # 提取 ERA5 特征
    feature_names = [
        'u10', 'v10', 't2m', 'z@1000', 'z@50', 'z@500', 'z@850', 'msl',
        'r@500', 'r@850', 'sp', 't@500', 't@850', 'tcwv', 'u@1000',
        'u@500', 'u@850', 'v@1000', 'v@500', 'v@850'
    ]

    Xt0_list, Xt1_list, Yt_list = [], [], []

    for i, name in enumerate(feature_names):
        if name not in valid_data:
            logging.warning(f"Feature '{name}' not found in data, skip.")
            continue

        raw = valid_data[name]
        raw_values = ensure_3d_shape(raw.values)   # (T, H, W)
        xt0, xt1, yt = dataset_to_sample(raw_values, Mean[i], Std[i])

        Xt0_list.append(xt0)
        Xt1_list.append(xt1)
        Yt_list.append(yt)

    if len(Xt0_list) == 0:
        logging.error(f"No features processed successfully for step {step}. Skip this month.")
        return

    # (N, H, W, C_var)
    Xt0 = np.stack(Xt0_list, axis=-1)
    Xt1 = np.stack(Xt1_list, axis=-1)
    Yt = np.stack(Yt_list, axis=-1)

    # 生成时间特征（使用 valid_time 的真实时间戳）
    time_features = []
    for t64 in valid_data['valid_time'].values:
        # 转成小时精度的字符串，再转成 datetime
        t_str = np.datetime_as_string(t64, unit='h')  # 'YYYY-MM-DDTHH'
        dt = datetime.strptime(t_str, "%Y-%m-%dT%H")
        time_features.append(fetch_time_features(dt))

    time_features = np.asarray(time_features)  # (T, D_time)

    n_time_total = time_features.shape[0]
    n_samples = Xt0.shape[0]  # 应该等于 n_time_total - 2

    if n_samples != n_time_total - 2:
        logging.warning(
            f"Time feature length mismatch at step {step}: "
            f"n_samples={n_samples}, n_time_total={n_time_total}. "
            f"Will slice by min(n_samples, n_time_total-2)."
        )
    n_samples_aligned = min(n_samples, n_time_total - 2)

    Xt0 = Xt0[:n_samples_aligned]
    Xt1 = Xt1[:n_samples_aligned]
    Yt = Yt[:n_samples_aligned]

    tf0 = time_features[:-2][:n_samples_aligned]   # (N, D_time)
    tf1 = time_features[1:-1][:n_samples_aligned]
    tf2 = time_features[2:][:n_samples_aligned]

    N, H, W, C_var = Xt0.shape
    D_time = tf0.shape[1]

    # broadcast 到 (N, H, W, D_time)
    tf0_grid = np.broadcast_to(tf0[:, None, None, :], (N, H, W, D_time))
    tf1_grid = np.broadcast_to(tf1[:, None, None, :], (N, H, W, D_time))
    tf2_grid = np.broadcast_to(tf2[:, None, None, :], (N, H, W, D_time))

    Xt0_final = np.concatenate([Xt0, tf0_grid], axis=-1)
    Xt1_final = np.concatenate([Xt1, tf1_grid], axis=-1)
    Yt_final = np.concatenate([Yt, tf2_grid], axis=-1)

    logging.info(
        f"Step {step} processed: Xt0={Xt0_final.shape}, "
        f"Xt1={Xt1_final.shape}, Yt={Yt_final.shape}"
    )

    out_file = out_dir / f"{step:03d}.parquet"
    write_month_parquet(step, Xt0_final, Xt1_final, Yt_final, out_file)


def dump_era5_to_parquet(out_dir: Path):
    """
    整体入口：从 start_time 到 end_time 逐月处理并写 Parquet。
    """
    out_dir.mkdir(exist_ok=True, parents=True)

    # =========
    # 这里给两个选项：
    # 1. 如果你要全量数据，可以用官方时间：
    # start_time = datetime(1979, 1, 1, 0, 0)
    # end_time   = datetime(2023, 2, 1, 0, 0)
    #
    # 2. 如果你现在只想复现你 ray 里那两天（方便测试），可以改成：
    #    注意：这里还是按“月”为单位扫，只是时间范围更窄。
    # =========
    start_time = datetime(2025, 11, 1, 0, 0)
    end_time = datetime(2025, 11, 3, 0, 0)

    cursor_time = start_time
    while cursor_time < end_time:
        try:
            fetch_dataset(cursor_time, out_dir)
        except Exception as e:
            logging.error(f"Error processing month {cursor_time.strftime('%Y-%m')}: {e}")
        cursor_time += relativedelta(months=1)


if __name__ == "__main__":
    out_dir = Path("./output/data/train_parquet")
    dump_era5_to_parquet(out_dir)
