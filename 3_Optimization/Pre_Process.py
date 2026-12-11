import os
import random
import argparse
import numpy as np
import pandas as pd

# =============================================================================
# 日期时间配置 —— 在代码最前面预先声明
# =============================================================================
# ★ 选择目标日期时间: 格式 "YYYY/MM/DD HH:00"
#    数据有效范围: 2025/10/23 12:00 ~ 2025/11/10 23:00 (445个可用小时)
#    修改此处即可切换优化目标小时
#    当前: 工作日晚高峰 (周三 18:00), 需求与换电机会均高于正午快照
DEFAULT_TARGET_DATETIME = "2025/11/05 18:00"
DATETIME_RANGE_START = "2025/10/23 12:00"
DATETIME_RANGE_END   = "2025/11/10 23:00"

# ★ 默认预测数据: CB_Hurdle 最优训练结果
#    修改 TRAINING_RESULT_DIR 即可切换训练结果来源
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_RESULT_DIR = os.path.normpath(os.path.join(
    _SCRIPT_DIR, "..", "2_Training", "Training_Results", "20260727_115935"
))
DEFAULT_PREDICTION_FILE = os.path.join(TRAINING_RESULT_DIR, "prediction_CB_Hurdle.csv")

# =============================================================================
# ★ 子区域切分接口 (region_partition)
# =============================================================================
# 把全部数值实验从"整片区域"缩到"某一个子区域"上, 只需要设置下面两个常量:
#     REGION_K  : 分区数 (10 或 20), 由 region_partition/build_partition.py 生成
#     REGION_ID : 该分区中的一个子区域编号, 例如 "R07"
#
# 两者都保持 None 时, 行为与改动前完全一致 —— 使用全部区域, 不引入任何回归。
#
# 全部下游函数 (prepare_optimize_inputs / build_travel_time_matrix_from_csv 等)
# 都会自动跟随该设置: 快照被裁剪到子区域, grid 集合、depot (子区域质心) 和
# 旅行时间矩阵随之收缩。
#
# 切换区域时可用以下命令查看候选与各区域的失衡程度:
#     python region_partition/region_api.py --k 20 --summary
#     python region_partition/region_api.py --k 20 --rank "2025/11/05 18:00"
REGION_K = None
REGION_ID = None

# region_partition 模块所在目录 (相对本文件定位, 便于整体搬移)
REGION_PARTITION_DIR = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", "..", "region_partition"))


def apply_region_filter(df, region_k=None, region_id=None):
    """把快照 DataFrame 裁剪到指定子区域。

    参数:
        df:        含 h3 列的快照 DataFrame
        region_k:  分区数; 默认取模块级 REGION_K
        region_id: 子区域编号; 默认取模块级 REGION_ID

    返回:
        DataFrame: 裁剪后的快照。未配置子区域时原样返回。

    注意: 当 region_k / region_id 已设置但 region_partition 不可用时, 这里会
    抛出异常而不是静默回退到全区域 —— 静默回退会让实验在错误的范围上跑完,
    比直接报错更难发现。
    """
    region_k = REGION_K if region_k is None else region_k
    region_id = REGION_ID if region_id is None else region_id

    if region_k is None and region_id is None:
        return df  # 默认: 全区域, 与原行为一致
    if region_k is None or region_id is None:
        raise ValueError(
            "REGION_K 与 REGION_ID 必须同时设置 (或同时为 None)。"
            f"当前: REGION_K={region_k!r}, REGION_ID={region_id!r}"
        )

    import sys
    if REGION_PARTITION_DIR not in sys.path:
        sys.path.insert(0, REGION_PARTITION_DIR)
    from region_api import load_index  # noqa: E402

    idx = load_index(int(region_k))
    filtered = idx.filter_frame(df, str(region_id))
    if filtered.empty:
        raise ValueError(
            f"区域过滤后为空: k={region_k}, region_id={region_id!r}。"
            f"请检查该区域编号是否存在于 partition_k{region_k} 中。"
        )
    return filtered


def resolve_region_depot(region_k, region_id):
    """子区域的 depot 坐标 —— 取分区文件中该区域的质心。

    与 "depot 位于活跃网格质心" 的全区约定同源, 只是换到子区域上计算。之所以
    从分区文件读而不是用快照网格现算, 是因为分区质心按日、按小时**恒定**:
    同一区域在不同时刻跑实验时 depot 不会漂移, 实例之间才可比。

    参数:
        region_k:  分区数 (10 或 20)
        region_id: 子区域编号, 例如 "R01"

    返回:
        (lat, lon)
    """
    import sys
    if REGION_PARTITION_DIR not in sys.path:
        sys.path.insert(0, REGION_PARTITION_DIR)
    from region_api import region_depot  # noqa: E402

    return region_depot(int(region_k), str(region_id))


def region_instance_label(region_k=None, region_id=None):
    """实例标签: 配置了子区域时返回如 ``"k20_R01"``, 否则返回 ``"full"``。

    写进实验产物 (目录名 / CSV 列), 用于区分同一批实验里跑的到底是全区还是子区域。
    """
    region_k = REGION_K if region_k is None else region_k
    region_id = REGION_ID if region_id is None else region_id
    if region_k is None or region_id is None:
        return "full"
    return f"k{int(region_k)}_{str(region_id)}"


def list_available_hours(file_path=None, start=None, end=None):
    """列出 CSV 文件中所有可用的唯一小时时间戳。

    参数:
        file_path: CSV 文件路径, 默认使用 DEFAULT_PREDICTION_FILE
        start:     起始时间 (str 或 None), 默认 DATETIME_RANGE_START
        end:       结束时间 (str 或 None), 默认 DATETIME_RANGE_END

    返回:
        list[pd.Timestamp]: 排序后的可用小时列表
    """
    if file_path is None:
        file_path = DEFAULT_PREDICTION_FILE
    if start is None:
        start = DATETIME_RANGE_START
    if end is None:
        end = DATETIME_RANGE_END

    df = pd.read_csv(file_path, usecols=["datetime"])
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    hours = df["datetime"].dt.floor("h").dropna().unique()
    hours = sorted(hours)

    start_ts = pd.Timestamp(start).floor("h")
    end_ts = pd.Timestamp(end).floor("h")
    hours_in_range = [h for h in hours if start_ts <= h <= end_ts]
    return hours_in_range


def select_random_datetime(file_path=None, start=None, end=None, seed=None):
    """从 CSV 文件的指定时间范围内随机选取一个小时的 datetime。

    参数:
        file_path: CSV 文件路径, 默认使用 DEFAULT_PREDICTION_FILE
        start:     起始时间 (str 或 None), 默认 DATETIME_RANGE_START
        end:       结束时间 (str 或 None), 默认 DATETIME_RANGE_END
        seed:      随机种子 (int 或 None), 用于结果可复现

    返回:
        str: 格式为 "YYYY/MM/DD HH:00" 的日期时间字符串
    """
    if seed is not None:
        random.seed(seed)

    hours = list_available_hours(file_path=file_path, start=start, end=end)
    if not hours:
        raise ValueError(
            f"No available hours found in range [{start}, {end}] "
            f"from file: {file_path or DEFAULT_PREDICTION_FILE}"
        )
    selected = random.choice(hours)
    return selected.strftime("%Y/%m/%d %H:%M")


# =============================================================================
# 验证与快照加载
# =============================================================================

def validate_required_columns(df, required_cols, dataset_name):
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name} missing required columns: {missing}")


def load_prediction_snapshot(file_path, target_datetime=DEFAULT_TARGET_DATETIME,
                            region_k=None, region_id=None):
    """读取指定时间点的全部节点预测数据。

    region_k / region_id 不为 None 时, 只保留落在该子区域内的节点
    (默认取模块级 REGION_K / REGION_ID; 两者均为 None 则保持全区域)。
    """
    df = pd.read_csv(file_path)
    validate_required_columns(df, ["datetime", "h3"], "prediction file")

    if "rent_pred" not in df.columns and "rent" not in df.columns:
        raise ValueError("prediction file must contain rent_pred or rent")
    if "return_pred" not in df.columns and "return" not in df.columns:
        raise ValueError("prediction file must contain return_pred or return")

    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    target_ts = pd.Timestamp(pd.to_datetime(target_datetime)).floor("h")
    hour_mask = df["datetime"].dt.floor("h") == target_ts
    snapshot_df = df.loc[hour_mask].copy()

    if snapshot_df.empty:
        raise ValueError(f"No rows found for target datetime {target_ts}.")

    snapshot_df["h3"] = snapshot_df["h3"].astype(str)
    snapshot_df = snapshot_df.drop_duplicates(subset=["h3"], keep="last").reset_index(drop=True)
    # 裁剪到子区域 (未配置时为空操作)
    snapshot_df = apply_region_filter(snapshot_df, region_k=region_k, region_id=region_id)
    return snapshot_df


def calculate_theta(snapshot_df):
    total_low = snapshot_df["low_power_bike_count"].sum()
    total_soon = snapshot_df["soon_low_power_bike_count"].sum()
    total_normal = snapshot_df["normal_power_bike_count"].sum()

    total_all_bikes = total_soon + total_normal

    if total_all_bikes > 0:
        # 计算全局比例
        theta_soon_global = float(total_soon / total_all_bikes)
        theta_normal_global = float(total_normal / total_all_bikes)
    return theta_soon_global, theta_normal_global


def build_grid_params_from_snapshot(
    snapshot_df,
    theta_soon_global=None,
    theta_normal_global=None,
):
    """把全节点切片整理成 Optimize / Utility 可直接使用的参数字典。"""
    required_cols = [
        "h3",
        "low_power_bike_count",
        "soon_low_power_bike_count",
        "normal_power_bike_count",
    ]
    validate_required_columns(snapshot_df, required_cols, "snapshot data")

    if theta_soon_global is None or theta_normal_global is None:
        theta_soon_global, theta_normal_global = calculate_theta(snapshot_df)

    rent_col = "rent_pred" if "rent_pred" in snapshot_df.columns else "rent"
    return_col = "return_pred" if "return_pred" in snapshot_df.columns else "return"

    grid_params = {}
    for row in snapshot_df.itertuples(index=False):
        node_id = str(getattr(row, "h3"))
        grid_params[node_id] = {
            "n_low": float(getattr(row, "low_power_bike_count")),
            "n_soon": float(getattr(row, "soon_low_power_bike_count")),
            "n_normal": float(getattr(row, "normal_power_bike_count")),
            "theta_soon": float(theta_soon_global),
            "theta_normal": float(theta_normal_global),
            "rho": float(getattr(row, return_col)),
            "lam": float(getattr(row, rent_col)),
            "datetime": pd.Timestamp(getattr(row, "datetime")),
        }

    return grid_params


def prepare_optimize_inputs(
    file_path,
    target_datetime=DEFAULT_TARGET_DATETIME,
    theta_soon_global=None,
    theta_normal_global=None,
    region_k=None,
    region_id=None,
):
    """一站式生成 Optimize 所需的 grids 与 grid_params。

    region_k / region_id: 把实例限制在一个子区域内 (见本文件顶部的区域切分接口)。
    注意 theta (回电/低电电池混合比例) 是在裁剪后的快照上计算的, 因此切换到子
    区域时该比例会自动变成该区域自身的比例, 而不是全区的平均比例。
    """
    snapshot_df = load_prediction_snapshot(
        file_path, target_datetime=target_datetime,
        region_k=region_k, region_id=region_id,
    )
    if theta_soon_global is None or theta_normal_global is None:
        theta_soon_global, theta_normal_global = calculate_theta(snapshot_df)
    grid_params = build_grid_params_from_snapshot(
        snapshot_df,
        theta_soon_global=theta_soon_global,
        theta_normal_global=theta_normal_global,
    )
    grids = list(grid_params.keys())
    return grids, grid_params, snapshot_df


def generate_offline_utility_matrix(grids, C_max, T_total, P_intervals, grid_params, calc_utility_func, progress_bar=None, y_levels=None):
    """
    预计算静态效用矩阵 Omega，实施连续时间向离散断点转换。

    参数:
    - grids: 区域内格点的ID集合列表
    - C_max: 车载电池最大容量限制
    - T_total: 规划周期总时长
    - P_intervals: 分段逼近的间隔数
    - grid_params: 字典，包含预测得到的各点初始状态 (n_low, n_soon, n_normal) 及流率 (rho, lam)
    - calc_utility_func: 先前实现的函数 calculate_operational_utility
    - y_levels: 可选，离散换电量列表。若为 None 则使用 range(1, C_max+1)

    返回:
    - Omega: 嵌套字典，结构为 Omega[j][y][s]
    - tau_list: 物理时间断点列表
    """
    tau_list = np.linspace(0, T_total, P_intervals + 1).tolist()
    _y_levels = sorted(y_levels) if y_levels is not None else range(1, C_max + 1)
    Omega = {}
    done_steps = 0
    for j in grids:
        Omega[j] = {}
        params = grid_params[j]

        for y in _y_levels:
            Omega[j][y] = {}
            for s, tau_s in enumerate(tau_list):
                utility_val = calc_utility_func(
                    u_j=tau_s,
                    y_j=y,
                    n_low=params["n_low"],
                    n_soon=params["n_soon"],
                    n_normal=params["n_normal"],
                    theta_soon_global=params["theta_soon"],
                    theta_normal_global=params["theta_normal"],
                    rho_j=params["rho"],
                    lam_j=params["lam"],
                    T=T_total,
                )
                Omega[j][y][s] = max(0.0, utility_val)
                done_steps += 1
                if progress_bar is not None:
                    progress_bar.update(done_steps, suffix=f"grid {j}")

    if progress_bar is not None:
        progress_bar.close("utility matrix ready")

    return Omega, tau_list


# -------------------------------------------------------------------------
# 网格间旅行时间计算 (基于经纬度 + Haversine 公式)
# -------------------------------------------------------------------------

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    使用 Haversine 公式计算两点之间的球面距离 (单位: km)。

    参数:
    - lat1, lon1: 起点纬度和经度 (度)
    - lat2, lon2: 终点纬度和经度 (度)

    返回:
    - distance: 两点间的球面距离 (km)
    """
    R = 6371.0  # 地球平均半径 (km)

    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))

    return R * c


def extract_grid_coordinates(snapshot_df):
    """
    从快照 DataFrame 中提取每个 grid 的经纬度。

    参数:
    - snapshot_df: 包含 'h3', 'latitude', 'longitude' 列的 DataFrame

    返回:
    - grid_coords: dict, grid_coords[grid_id] = (latitude, longitude)
    """
    validate_required_columns(snapshot_df, ["h3", "latitude", "longitude"], "snapshot for coordinates")

    grid_coords = {}
    for row in snapshot_df.itertuples(index=False):
        grid_id = str(getattr(row, "h3"))
        lat = float(getattr(row, "latitude"))
        lon = float(getattr(row, "longitude"))
        grid_coords[grid_id] = (lat, lon)

    return grid_coords


def calculate_travel_time_matrix(grids, grid_coords, vehicle_speed_kmh=30.0):
    """
    计算网格间的旅行时间矩阵，基于经纬度坐标和恒定车速。

    参数:
    - grids: 格点 ID 列表
    - grid_coords: dict, grid_coords[grid_id] = (latitude, longitude)
    - vehicle_speed_kmh: 车辆恒定行驶速度 (km/h)，默认 30 km/h

    返回:
    - travel_time: dict of dict, travel_time[i][j] 表示从 grid i 到 grid j 的旅行时间 (小时)
    """
    if vehicle_speed_kmh <= 0:
        raise ValueError("vehicle_speed_kmh must be positive.")

    travel_time = {}
    for i in grids:
        travel_time[i] = {}
        lat_i, lon_i = grid_coords[i]
        for j in grids:
            if i == j:
                travel_time[i][j] = 0.0
            else:
                lat_j, lon_j = grid_coords[j]
                dist_km = haversine_distance(lat_i, lon_i, lat_j, lon_j)
                travel_time[i][j] = dist_km / vehicle_speed_kmh

    return travel_time


def build_travel_time_matrix_from_csv(file_path, target_datetime=DEFAULT_TARGET_DATETIME,
                                      vehicle_speed_kmh=30.0, region_k=None, region_id=None):
    """
    一站式从 CSV 文件读取数据并构建旅行时间矩阵。

    参数:
    - file_path: CSV 文件路径 (需包含 h3, latitude, longitude 列)
    - target_datetime: 目标时间点
    - vehicle_speed_kmh: 车辆恒定行驶速度 (km/h)，默认 30 km/h
    - region_k / region_id: 限制到某个子区域 (见本文件顶部的区域切分接口)

    返回:
    - travel_time: dict of dict, travel_time[i][j] 旅行时间 (小时)
    - grids: 格点 ID 列表
    - grid_coords: dict, 各格点的经纬度
    """
    snapshot_df = load_prediction_snapshot(
        file_path, target_datetime=target_datetime,
        region_k=region_k, region_id=region_id,
    )
    grids = list(snapshot_df["h3"].astype(str))
    grid_coords = extract_grid_coordinates(snapshot_df)
    travel_time = calculate_travel_time_matrix(grids, grid_coords, vehicle_speed_kmh=vehicle_speed_kmh)
    return travel_time, grids, grid_coords


# =============================================================================
# CLI: 预处理工具入口 —— 支持日期时间选择声明
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pre_Process: extract the snapshot data for the specified hour from the prediction CSV and output a summary",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Usage examples:
  python Pre_Process.py                                          # use the default time %s
  python Pre_Process.py --datetime "2025/11/02 12:00"            # specify a concrete time
  python Pre_Process.py --random                                 # randomly select one available hour
  python Pre_Process.py --random --seed 42                       # random selection (fixed seed)
  python Pre_Process.py --list-hours                             # list all available hours
  python Pre_Process.py --list-hours --start "2025/10/24" --end "2025/10/27"
  python Pre_Process.py --file path/to/other.csv                 # specify another CSV file
        """ % DEFAULT_TARGET_DATETIME,
    )
    parser.add_argument(
        "--file", type=str, default=DEFAULT_PREDICTION_FILE,
        help=f"prediction data CSV file path (default: {os.path.basename(DEFAULT_PREDICTION_FILE)})"
    )
    parser.add_argument(
        "--datetime", type=str, default=None,
        help="target datetime, format: 'YYYY/MM/DD HH:MM' or 'YYYY/MM/DD HH:00' (e.g., '2025/11/02 12:00')"
    )
    parser.add_argument(
        "--random", action="store_true",
        help="randomly select one from the available hours (range: %s ~ %s)" % (DATETIME_RANGE_START, DATETIME_RANGE_END)
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="use together with --random to fix the random seed for reproducible results"
    )
    parser.add_argument(
        "--start", type=str, default=DATETIME_RANGE_START,
        help=f"start time for the random selection (default: {DATETIME_RANGE_START})"
    )
    parser.add_argument(
        "--end", type=str, default=DATETIME_RANGE_END,
        help=f"end time for the random selection (default: {DATETIME_RANGE_END})"
    )
    parser.add_argument(
        "--list-hours", action="store_true",
        help="list all available hours in the CSV and exit"
    )

    args = parser.parse_args()

    # =========================================================================
    # 模式 1: 列出所有可用小时
    # =========================================================================
    if args.list_hours:
        hours = list_available_hours(
            file_path=args.file,
            start=args.start,
            end=args.end,
        )
        print(f"File: {args.file}")
        print(f"Time range: {args.start} ~ {args.end}")
        print(f"Available hours: {len(hours)}")
        print("-" * 40)
        for h in hours:
            print(h.strftime("%Y/%m/%d %H:%M"))
        exit(0)

    # =========================================================================
    # 模式 2: 确定目标日期时间
    # =========================================================================
    if args.random:
        target_datetime = select_random_datetime(
            file_path=args.file,
            start=args.start,
            end=args.end,
            seed=args.seed,
        )
        print("=" * 60)
        print("  [Random] Random selection mode — selected randomly from the available hours")
        if args.seed is not None:
            print(f"  Random seed: {args.seed}")
    elif args.datetime is not None:
        target_datetime = args.datetime
        print("=" * 60)
        print("  [Specified] User-specified datetime mode")
    else:
        target_datetime = DEFAULT_TARGET_DATETIME
        print("=" * 60)
        print("  [Default] Using the default datetime mode")

    print(f"  Selected target datetime: {target_datetime}")
    print(f"  Data file: {args.file}")
    print("=" * 60)

    # =========================================================================
    # 模式 3: 加载快照并输出摘要
    # =========================================================================
    grids, grid_params, snapshot_df = prepare_optimize_inputs(
        file_path=args.file,
        target_datetime=target_datetime,
    )

    print(f"\n  [OK] Snapshot loaded successfully")
    print(f"  Node count: {len(grids)}")
    print(f"  Selected hour: {pd.Timestamp(target_datetime).floor('h')}")
    print(f"\n  Preview of the first 5 nodes:")
    print(snapshot_df[["h3", "datetime", "rent_pred", "return_pred"]].head().to_string(index=False))
