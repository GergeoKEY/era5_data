import dask
import numpy as np
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import xarray as xr
import pickle
from pathlib import Path
import logging

from graph_tools import fetch_time_features
# level在INFO及以上级别的日志
logging.basicConfig(level=logging.INFO,format="%(asctime)s - %(levelname)s - %(message)s")

np.random.seed(2022)

# 这个文件使用NetCDF作为文件的存储

DATADIR = './output/rawdata/era5_6_hourly'
SCALER_PATH = Path('./output/data/scaler.pkl')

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
    'geopotential':'z',
    'relative_humidity':'r',
    'temperature':'t',
    'u_component_of_wind':'u',
    'v_component_of_wind':'v'
}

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

def dataset_to_sample(raw_data, mean, std):
    """和官方版本相同，把时序做成 (xt0, xt1, yt)"""
    tmpdata = (raw_data - mean) / std

    xt0 = tmpdata[:-2]
    xt1 = tmpdata[1:-1]
    yt = tmpdata[2:]

    return xt0, xt1, yt


def ensure_3d_shape(data: np.ndarray) -> np.ndarray:
    """
    处理 xarray DataArray 的 .values，确保是 (time, lat, lon) 形状。
    """
    if data.ndim == 4:
        if data.shape[1]==0:
            logging.warning(f"Data has empty second dimension: {data.shape}. Filling with zeros.")
            filled = np.zeros((data.shape[0],1,data.shape[2],data.shape[3]),dtype=data.dtype)
            return filled[:, 0, :, :]
        elif data.shape[1] == 1:
            return data[:, 0, :, :]
        else:
            raise ValueError(f"Unexpected 4D data shape: {data.shape}. Cannot ensure 3D shape.")
    elif data.ndim==3:
        return data
    else:
        raise ValueError(f"Unexpected data shape: {data.shape}. Cannot ensure 3D shape.")
    
def load_ndf(time_scale):
    """
    按照给定时间范围，从所有变量的 nc 文件中读数据，并 merge 在一起。
    """
    datas = []
    for file in DATANAMES:
        path_pattern = f'{DATADIR}/{file}/*.nc'
        logging.info(f"Opening dataset: {path_pattern}")
        # 官方用的是 time 坐标，这里统一使用
        tmp = xr.open_mfdataset(path_pattern, combine='by_coords').sel(valid_time=time_scale)

        if '@' in file:
            k, v = file.split('@')
            tmp = tmp.rename_vars({DATAMAP[k]: f'{DATAMAP[k]}@{v}'})
        datas.append(tmp)
    with dask.config.set(**{'array.slicing.split_large_chunks': False}):
        valid_data = xr.merge(datas, compat="identical", join="inner")
    return valid_data



def write_netcdf_per_month(step: int,
                           Xt0: np.ndarray,
                           Xt1: np.ndarray,
                           Yt: np.ndarray,
                           out_file: Path):
    """
    把一个月的数据写成一个 NetCDF 文件。
    格式：
    - dimensions: sample (时间样本数), lat, lon, channels
    - variables: xt0, xt1, yt (每个都是 [sample, lat, lon, channels])
    """
    n_sample, lat, lon, channels = Xt0.shape
    logging.info(
        f"Writing NetCDF for step={step} with "
        f"{n_sample} samples, lat={lat}, lon={lon}, channels={channels} -> {out_file}"
    )

    # 创建 xarray Dataset
    ds = xr.Dataset(
        {
            'xt0': (['sample', 'lat', 'lon', 'channels'], Xt0),
            'xt1': (['sample', 'lat', 'lon', 'channels'], Xt1),
            'yt': (['sample', 'lat', 'lon', 'channels'], Yt),
        },
        coords={
            'sample': np.arange(n_sample),
            'lat': np.arange(lat),
            'lon': np.arange(lon),
            'channels': np.arange(channels),
        },
        attrs={
            'step': step,
            'description': 'ERA5 processed data for GraphCast/FourCastNet training',
            'format': 'NetCDF4',
        }
    )

    # 写入 NetCDF 文件（使用压缩以节省空间）
    encoding = {
        'xt0': {'zlib': True, 'complevel': 4, 'dtype': 'float32'},
        'xt1': {'zlib': True, 'complevel': 4, 'dtype': 'float32'},
        'yt': {'zlib': True, 'complevel': 4, 'dtype': 'float32'},
    }
    ds.to_netcdf(out_file, format='NETCDF4', encoding=encoding)

    logging.info(f"NetCDF file written: {out_file}")


def fetch_dataset(cursor_time:datetime,out_dir: Path):
    """
    处理某一个月的数据：
    1. 裁剪时间范围
    2. 加载 nc 数据并 merge
    3. 做标准化 + (xt0, xt1, yt) 构造
    4. 拼接时间特征
    5. 写成 netcdf 文件

    完全模仿官方的 fetch_dataset 函数逻辑
    """

    # 首先计算step
    step = (cursor_time.year - 1979) * 12 + (cursor_time.month - 1) + 1
    start = cursor_time.strftime('%Y-%m-%d %H:%M:%S')
    end = (cursor_time + relativedelta(months=1, hours=7)).strftime('%Y-%m-%d %H:%M:%S')
    logging.info(f'Step {step} | from {start} to {end}')

    time_scale = slice(start,end)

    # 1.加载scaler.pkl
    if not SCALER_PATH.exists():
        logging.error(f"scaler.pkl not found at {SCALER_PATH}")
        return

    with open(SCALER_PATH, "rb") as f:
        pkl = pickle.load(f)
        Mean = pkl["mean"]
        Std = pkl["std"]
    
    #2.加载ERA5数据
    valid_data = load_ndf(time_scale)
    # 3. era5 features - 完全模仿官方的处理流程
    Xt0_list, Xt1_list, Yt_list = [], [], []
    for i,name in enumerate(FEATURE_NAMES):
        try:
            if name in valid_data:
                raw = valid_data[name]
                raw_values = ensure_3d_shape(raw.values)  # (time, lat, lon)

                # split sample data
                xt0, xt1, yt = dataset_to_sample(raw_values, Mean[i], Std[i])
                
                Xt0_list.append(xt0)
                Xt1_list.append(xt1)
                Yt_list.append(yt)
            else:
                logging.warning(f"Feature '{name}' not found in data for step {step}, skip.")
        except Exception as e:
            logging.error(f"Error processing feature '{name}' (index {i}) for step {step}: {e}")

    # 一些调试信息
    if len(Xt0_list)==0:
        logging.error(f"No features were successfully processed for step {step}.")
        return
    
    Xt0 = np.stack(Xt0_list,axis=-1) # (T-2, lat, lon, C_feature)
    Xt1 = np.stack(Xt1_list,axis=-1) # (T-2, lat, lon, C_feature)
    Yt = np.stack(Yt_list,axis=-1) # (T-2, lat, lon, C_feature)

    # 4. time-dependent features - 完全模仿官方的时间特征生成
    time_features_list = []
    for i in range(len(valid_data['valid_time'])):
        # 注意：官方这里用的是 cursor_time + timedelta(hours=6) * i
        tmp_cursor = cursor_time + timedelta(hours=6) * i
        tmp_feats = fetch_time_features(tmp_cursor)
        time_features_list.append(tmp_feats)
    
    time_features = np.asarray(time_features_list)  # (T, lat, lon, 2)
    # 5. 拼接时间特征 - 模仿官方的处理（注意官方用的是 [:, 1:] 去掉了第一个纬度）
    # 官方代码：Xt0 = np.concatenate([Xt0[:, 1:], time_features[:-2]], axis=-1)
    # 这里的 [:, 1:] 是去掉第一个纬度（可能是南极点），我们也保持一致
    Xt0_processed = np.concatenate([Xt0[:, 1:], time_features[:-2]], axis=-1)
    Xt1_processed = np.concatenate([Xt1[:, 1:], time_features[1:-1]], axis=-1)
    Yt_processed = np.concatenate([Yt[:, 1:], time_features[2:]], axis=-1)

    logging.info(
        f"Step {step} processed. Shapes: "
        f"Xt0={Xt0_processed.shape}, Xt1={Xt1_processed.shape}, Yt={Yt_processed.shape}"
    )
     # 6. 写成 netcdf 文件（每 step 一个文件）
    out_file = out_dir / f"{step:03d}.nc"
    write_netcdf_per_month(step, Xt0_processed, Xt1_processed, Yt_processed, out_file)


# ----------------- 批量处理 -----------------
def dump_era5(out_dir: Path):
    """
    批量处理 ERA5 数据，完全模仿官方的 dump_era5 函数
    """
    out_dir.mkdir(exist_ok=True, parents=True)

    # 时间范围（可根据需要修改）
    start_time = datetime(2025, 11, 1, 0, 0)
    end_time = datetime(2025, 12, 1, 0, 0)

    cursor_time = start_time
    while cursor_time < end_time:
        try:
            fetch_dataset(cursor_time, out_dir)
        except Exception as e:
            logging.error(f"Error processing month {cursor_time.strftime('%Y-%m')}: {e}")
        cursor_time += relativedelta(months=1)


if __name__ == "__main__":
    # 训练集和验证集分别输出到不同目录
    train_out_dir = Path("./output/data/train_netcdf")
    val_out_dir = Path("./output/data/val_netcdf")

    # 这里简单起见，先全部生成到 train_netcdf
    # 实际使用时可以根据时间范围分别生成训练集和验证集
    dump_era5(train_out_dir)




import dask
import numpy as np
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import xarray as xr
import pickle
from pathlib import Path
import logging

from graph_tools import fetch_time_features

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")

np.random.seed(2022)

# 串行地按月读取 ERA5 → 生成 (Xt0, Xt1, Yt) + 时间特征 → 写成本地 NetCDF 文件
# 模仿官方 convert_era5_hourly.py，但使用 NetCDF 替代 ffrecord

DATADIR = './output/rawdata/era5_6_hourly/'
SCALER_PATH = Path("./output/data/scaler.pkl")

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
    """和官方版本相同，把时序做成 (xt0, xt1, yt)"""
    tmpdata = (raw_data - mean) / std

    xt0 = tmpdata[:-2]
    xt1 = tmpdata[1:-1]
    yt = tmpdata[2:]

    return xt0, xt1, yt


def ensure_3d_shape(data: np.ndarray) -> np.ndarray:
    """
    处理 xarray DataArray 的 .values，确保是 (time, lat, lon) 形状。
    """
    if data.ndim == 4:
        # (time, level, lat, lon)
        if data.shape[1] == 0:
            logging.warning(f"Data has empty second dimension: {data.shape}. Filling with zeros.")
            filled = np.zeros((data.shape[0], 1, data.shape[2], data.shape[3]), dtype=data.dtype)
            return filled[:, 0, :, :]
        elif data.shape[1] == 1:
            return data[:, 0, :, :]
        else:
            raise ValueError(f"Unexpected 4D data shape: {data.shape}. Cannot ensure 3D shape.")
    elif data.ndim == 3:
        return data
    else:
        raise ValueError(f"Unexpected data shape: {data.shape}. Cannot ensure 3D shape.")


def load_ndf(time_scale):
    """
    按照给定时间范围，从所有变量的 nc 文件中读数据，并 merge 在一起。
    """
    datas = []
    for file in DATANAMES:
        path_pattern = f'{DATADIR}/{file}/*.nc'
        logging.info(f"Opening dataset: {path_pattern}")

        # 官方用的是 time 坐标，这里统一使用
        tmp = xr.open_mfdataset(path_pattern, combine='by_coords').sel(valid_time=time_scale)

        if '@' in file:
            k, v = file.split('@')
            tmp = tmp.rename_vars({DATAMAP[k]: f'{DATAMAP[k]}@{v}'})

        datas.append(tmp)

    with dask.config.set(**{'array.slicing.split_large_chunks': False}):
        valid_data = xr.merge(datas, compat="identical", join="inner")

    return valid_data


def write_netcdf_per_month(step: int,
                           Xt0: np.ndarray,
                           Xt1: np.ndarray,
                           Yt: np.ndarray,
                           out_file: Path):
    """
    把一个月的数据写成一个 NetCDF 文件。
    格式：
    - dimensions: sample (时间样本数), lat, lon, channels
    - variables: xt0, xt1, yt (每个都是 [sample, lat, lon, channels])
    """
    n_sample, lat, lon, channels = Xt0.shape
    logging.info(
        f"Writing NetCDF for step={step} with "
        f"{n_sample} samples, lat={lat}, lon={lon}, channels={channels} -> {out_file}"
    )

    # 创建 xarray Dataset
    ds = xr.Dataset(
        {
            'xt0': (['sample', 'lat', 'lon', 'channels'], Xt0),
            'xt1': (['sample', 'lat', 'lon', 'channels'], Xt1),
            'yt': (['sample', 'lat', 'lon', 'channels'], Yt),
        },
        coords={
            'sample': np.arange(n_sample),
            'lat': np.arange(lat),
            'lon': np.arange(lon),
            'channels': np.arange(channels),
        },
        attrs={
            'step': step,
            'description': 'ERA5 processed data for GraphCast/FourCastNet training',
            'format': 'NetCDF4',
        }
    )

    # 写入 NetCDF 文件（使用压缩以节省空间）
    encoding = {
        'xt0': {'zlib': True, 'complevel': 4, 'dtype': 'float32'},
        'xt1': {'zlib': True, 'complevel': 4, 'dtype': 'float32'},
        'yt': {'zlib': True, 'complevel': 4, 'dtype': 'float32'},
    }
    ds.to_netcdf(out_file, format='NETCDF4', encoding=encoding)

    logging.info(f"NetCDF file written: {out_file}")


# ----------------- 主处理逻辑（单月） -----------------
def fetch_dataset(cursor_time: datetime, out_dir: Path):
    """
    处理某一个月的数据：
    1. 裁剪时间范围
    2. 加载 nc 数据并 merge
    3. 做标准化 + (xt0, xt1, yt) 构造
    4. 拼接时间特征
    5. 写成 netcdf 文件

    完全模仿官方的 fetch_dataset 函数逻辑
    """
    # 计算 step（和官方一致）
    step = (cursor_time.year - 1979) * 12 + (cursor_time.month - 1) + 1
    start = cursor_time.strftime('%Y-%m-%d %H:%M:%S')
    end_dt = cursor_time + relativedelta(months=1, hours=7)
    end = end_dt.strftime('%Y-%m-%d %H:%M:%S')

    logging.info(f'Step {step} | from {start} to {end}')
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

    # 3. era5 features - 完全模仿官方的处理流程
    Xt0_list, Xt1_list, Yt_list = [], [], []

    for i, name in enumerate(FEATURE_NAMES):
        try:
            if name in valid_data:
                raw = valid_data[name]
                raw_values = ensure_3d_shape(raw.values)  # (time, lat, lon)

                # split sample data
                xt0, xt1, yt = dataset_to_sample(raw_values, Mean[i], Std[i])

                Xt0_list.append(xt0)
                Xt1_list.append(xt1)
                Yt_list.append(yt)
            else:
                logging.warning(f"Feature '{name}' not found in data for step {step}, skip.")
        except Exception as e:
            logging.error(f"Error processing feature '{name}' (index {i}) for step {step}: {e}")

    if len(Xt0_list) == 0:
        logging.error(f"No features were successfully processed for step {step}.")
        return

    Xt0 = np.stack(Xt0_list, axis=-1)  # (T-2, lat, lon, C_feature)
    Xt1 = np.stack(Xt1_list, axis=-1)
    Yt = np.stack(Yt_list, axis=-1)

    # 4. time-dependent features - 完全模仿官方的时间特征生成
    time_features_list = []
    for i in range(len(valid_data['valid_time'])):
        # 注意：官方这里用的是 cursor_time + timedelta(hours=6) * i
        tmp_cursor = cursor_time + timedelta(hours=6) * i
        tmp_feats = fetch_time_features(tmp_cursor)
        time_features_list.append(tmp_feats)

    time_features = np.asarray(time_features_list)  # (T, lat, lon, 2)

    # 5. 拼接时间特征 - 模仿官方的处理（注意官方用的是 [:, 1:] 去掉了第一个纬度）
    # 官方代码：Xt0 = np.concatenate([Xt0[:, 1:], time_features[:-2]], axis=-1)
    # 这里的 [:, 1:] 是去掉第一个纬度（可能是南极点），我们也保持一致
    Xt0_processed = np.concatenate([Xt0[:, 1:], time_features[:-2]], axis=-1)
    Xt1_processed = np.concatenate([Xt1[:, 1:], time_features[1:-1]], axis=-1)
    Yt_processed = np.concatenate([Yt[:, 1:], time_features[2:]], axis=-1)

    logging.info(
        f"Step {step} processed. Shapes: "
        f"Xt0={Xt0_processed.shape}, Xt1={Xt1_processed.shape}, Yt={Yt_processed.shape}"
    )

    # 6. 写成 netcdf 文件（每 step 一个文件）
    out_file = out_dir / f"{step:03d}.nc"
    write_netcdf_per_month(step, Xt0_processed, Xt1_processed, Yt_processed, out_file)


# ----------------- 批量处理 -----------------
def dump_era5(out_dir: Path):
    """
    批量处理 ERA5 数据，完全模仿官方的 dump_era5 函数
    """
    out_dir.mkdir(exist_ok=True, parents=True)

    # 时间范围（可根据需要修改）
    start_time = datetime(1979, 1, 1, 0, 0)
    end_time = datetime(1979, 3, 1, 0, 0)

    cursor_time = start_time
    while cursor_time < end_time:
        try:
            fetch_dataset(cursor_time, out_dir)
        except Exception as e:
            logging.error(f"Error processing month {cursor_time.strftime('%Y-%m')}: {e}")
        cursor_time += relativedelta(months=1)


if __name__ == "__main__":
    # 训练集和验证集分别输出到不同目录
    train_out_dir = Path("./output/data/train_netcdf")
    val_out_dir = Path("./output/data/val_netcdf")

    # 这里简单起见，先全部生成到 train_netcdf
    # 实际使用时可以根据时间范围分别生成训练集和验证集
    dump_era5(train_out_dir)

