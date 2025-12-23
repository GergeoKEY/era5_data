"""
这段代码的作用是把ERA5的按6小时分辨率的NetCDF数据汇总并转换为训练数据文件（ffrecord格式）
输出为每月一个 .ffr 文件（FileWriter 写入的二进制 pickle 序列），
每条记录是一个三元组 (Xt0_slice, Xt1_slice, Yt_slice)：
  - Xt0: t, t+6h 前两个时间步的输入（标准化后）
  - Xt1: t+6h, t+12h 前两个时间步
  - Yt : t+12h 的目标
脚本假定已经存在一个 scaler.pkl 用于去均值 / 标准化。
"""


import dask
import numpy as np
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import xarray as xr
import pickle
from pathlib import Path

from ffrecord import FileWriter
from data_factory.graph_tools import fetch_time_features

np.random.seed(2022)
# 原始 ERA5 NetCDF 文件所在目录（每个变量有自己的子目录）
DATADIR = './output/rawdata/era5_6_hourly/'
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


def dataset_to_sample(raw_data, mean, std):
    """
    将单变量时间序列（raw_data,xarray 数据数组）标准化并切片为训练样本。
    输入:
      raw_data: xarray.DataArray，按 time 排序，shape: (time, lat, lon) 或类似
      mean, std: 用于该变量的标量均值与标准差（与 raw_data 的第一个维度 time 对齐）
    输出:
      xt0, xt1, yt: numpy arrays 或 xarray 对象的切片（去标准化后），
        xt0 = normalized[:-2]    (t0, t1, ... t_{n-3})
        xt1 = normalized[1:-1]   (t1, t2, ... t_{n-2})
        yt  = normalized[2:]     (t2, t3, ... t_{n-1})
    注意:
      返回的三个数组在 time 轴上是对齐的：(sample_idx, lat, lon)
    """
    tmpdata = (raw_data - mean) / std

    xt0 = tmpdata[:-2] # t, t+6h, ... 到倒数第三个时间步
    xt1 = tmpdata[1:-1]# t+6h, ... 到倒数第二个时间步
    yt = tmpdata[2:]   # t+12h, ... 到最后一个时间步

    return xt0, xt1, yt


# def write_dataset(x0, x1, y, out_file):
#   """
#   将样本写入 ffrecord（自定义二进制格式，内部利用 pickle 序列化每条样本）
#   """
#     n_sample = x0.shape[0]

#     # 初始化ffrecord
#     writer = FileWriter(out_file, n_sample)

#     for item in zip(x0, x1, y):
#         bytes_ = pickle.dumps(item)
#         writer.write_one(bytes_)
#     writer.close()

def write_dataset(x0,x1,y,out_file):
     # x0, x1, y 的 shape 为 (T, H, W, C)
     T,H,W,C = x0.shape
     ds = xr.Dataset(
        {
            "x0": (("time", "lat", "lon", "channel"), x0),
            "x1": (("time", "lat", "lon", "channel"), x1),
            "y":  (("time", "lat", "lon", "channel"), y),
        },
        coords={
            "time": np.arange(T),
            "lat": np.arange(H),
            "lon": np.arange(W),
            "channel": np.arange(C),
        }
    )
    # 写成 netcdf
    ds.to_netcdf(out_file)
    print(f"Saved: {out_file}")


def load_ndf(time_scale):
    """
    读取 DATANAMES 中列出的所有变量，合并为一个 xarray.Dataset，
    仅选择 time 在 time_scale（slice(start, end)）范围内的数据。

    time_scale: slice(start_str, end_str) 格式，兼容 xarray .sel(time=...)
    返回:
      valid_data: xarray.Dataset，包含所有变量并对 time 对齐
    """
    datas = []
    for file in DATANAMES:
        tmp = xr.open_mfdataset(f'{DATADIR}/{file}/*.nc', combine='by_coords').sel(time=time_scale)
        if '@' in file:
            k, v = file.split('@')
            tmp = tmp.rename_vars({DATAMAP[k]: f'{DATAMAP[k]}@{v}'})
        datas.append(tmp)
    with dask.config.set(**{'array.slicing.split_large_chunks': False}):
        valid_data = xr.merge(datas, compat="identical", join="inner")

    return valid_data


def fetch_dataset(cursor_time, out_dir):
    """
    处理以 cursor_time（当月起始时间）为基准的一个月数据，生成标准化后的训练样本并写入 out_dir。
    cursor_time: datetime (如 1979-01-01 00:00:00)
    out_dir: pathlib.Path（目录），输出文件命名为 '{step:03d}.ffr'，step 表征从 1979-01 起的月份序号
    """
    # 计算月份编号 step（从 1979 年 1 月开始计数：1979-01 -> 1）
    step = (cursor_time.year - 1979) * 12 + (cursor_time.month - 1) + 1
    start = cursor_time.strftime('%Y-%m-%d %H:%M:%S')
    # 这里end为什么要加1个月
    end = (cursor_time + relativedelta(months=1, hours=7)).strftime('%Y-%m-%d %H:%M:%S')
    print(f'Step {step} | from {start} to {end}')

    time_scale = slice(start, end)

    with open("./output/data/scaler.pkl", "rb") as f:
        pkl = pickle.load(f)
        Mean = pkl["mean"]
        Std = pkl["std"]

    valid_data = load_ndf(time_scale)

    # era5 features
    # --- 将每个变量切分为 (xt0, xt1, yt) 并收集到列表中 ---
    Xt0, Xt1, Yt = [], [], []
    for i, name in enumerate(['u10', 'v10', 't2m', 'z@1000', 'z@50', 'z@500', 'z@850', 'msl', 'r@500', 'r@850', 'sp', 't@500', 't@850', 'tcwv', 'u@1000', 'u@500', 'u@850', 'v@1000', 'v@500', 'v@850']):
        raw = valid_data[name]

        # split sample data
        xt0, xt1, yt = dataset_to_sample(raw, Mean[i], Std[i])

        Xt0.append(xt0)
        Xt1.append(xt1)
        Yt.append(yt)

    # 把按变量堆叠到最后一个轴：结果形状 (time_samples, lat, lon, n_vars)
    Xt0 = np.stack(Xt0, axis=-1)
    Xt1 = np.stack(Xt1, axis=-1)
    Yt = np.stack(Yt, axis=-1)

    # time-dependent features
    time_features = []
    for i in range(len(valid_data['time'])):
        cursor_time = cursor_time + timedelta(hours=6) * i
        tmp_feats = fetch_time_features(cursor_time)
        time_features.append(tmp_feats)
    time_features = np.asarray(time_features)

    Xt0 = np.concatenate([Xt0[:, 1:], time_features[:-2]], axis=-1)
    Xt1 = np.concatenate([Xt1[:, 1:], time_features[1:-1]], axis=-1)
    Yt = np.concatenate([Yt[:, 1:], time_features[2:]], axis=-1)
    print(f"Xt0.shape: {Xt0.shape}, Xt1.shape: {Xt1.shape}, Yt.shape: {Yt.shape}\n")

    write_dataset(Xt0, Xt1, Yt, out_dir / f"{step:03d}.nc")


def dump_era5(out_dir):
    """
    主流程：遍历从 1979-01 到 2023-02 的每个月，调用 fetch_dataset 生成对应的 .ffr 文件
    """
    out_dir.mkdir(exist_ok=True, parents=True)

    start_time = datetime(1979, 1, 1, 0, 0)
    end_time = datetime(2023, 2, 1, 0, 0)

    cursor_time = start_time
    while True:
        if cursor_time >= end_time:
            break

        fetch_dataset(cursor_time, out_dir)
        # 每次前进一个月
        cursor_time += relativedelta(months=1)


if __name__ == "__main__":
    out_dir = Path("./output/data/train_nc")
    dump_era5(out_dir)
