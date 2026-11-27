"""经纬度二维高斯禁飞区威胁模型。"""

import numpy as np
from numba import njit

from config import config


THREAT_CENTERS_DEG = np.asarray(config.threat_centers_deg, dtype=np.float64)
THREAT_SIGMAS_DEG = np.asarray(config.threat_sigmas_deg, dtype=np.float64)
R_EARTH = config.r0
REFERENCE_N_STEPS = config.n_steps
REFERENCE_LON_START = np.deg2rad(config.init_lon_deg)
REFERENCE_LAT_START = np.deg2rad(config.init_lat_deg)
REFERENCE_LON_END = np.deg2rad(config.target_lon_deg)
REFERENCE_LAT_END = np.deg2rad(config.target_lat_deg)
REFERENCE_SPEED = 0.5 * (config.init_v + config.target_v)


@njit(cache=True)
def compute_threat(lon, lat):
    """计算单个经纬度位置的总威胁值，经纬度单位为弧度。

    每个禁飞区的经度和纬度方向共用同一角尺度，
    总威胁是所有禁飞区二维高斯威胁值之和。
    """
    lon_deg = np.rad2deg(lon)
    lat_deg = np.rad2deg(lat)
    total = 0.0
    for i in range(len(THREAT_SIGMAS_DEG)):
        center_lon_deg = THREAT_CENTERS_DEG[i, 0]
        center_lat_deg = THREAT_CENTERS_DEG[i, 1]
        sigma_deg = THREAT_SIGMAS_DEG[i]
        delta_lon = lon_deg - center_lon_deg
        delta_lat = lat_deg - center_lat_deg
        normalizer = 1.0 / (2.0 * np.pi * sigma_deg * sigma_deg)
        total += normalizer * np.exp(
            -0.5 * (
                (delta_lon / sigma_deg) ** 2
                + (delta_lat / sigma_deg) ** 2
            )
        )
    return total


@njit(cache=True)
def compute_threat_history(lon, lat):
    """计算整条轨迹上各采样点的威胁值。"""
    values = np.empty(len(lon), dtype=np.float64)
    for i in range(len(lon)):
        values[i] = compute_threat(lon[i], lat[i])
    return values


@njit(cache=True)
def _ground_distance(lon1, lat1, lon2, lat2):
    """计算地球表面两个经纬度点之间的大圆距离。"""
    delta_lon = lon2 - lon1
    delta_lat = lat2 - lat1
    sin_half_lat = np.sin(0.5 * delta_lat)
    sin_half_lon = np.sin(0.5 * delta_lon)
    haversine = (
        sin_half_lat * sin_half_lat
        + np.cos(lat1) * np.cos(lat2) * sin_half_lon * sin_half_lon
    )
    haversine = min(1.0, max(0.0, haversine))
    central_angle = 2.0 * np.arctan2(
        np.sqrt(haversine), np.sqrt(1.0 - haversine)
    )
    return R_EARTH * central_angle


@njit(cache=True)
def compute_cumulative_threat(lon, lat, tf):
    """用梯形法计算等时间间隔轨迹的累计威胁。"""
    n_samples = len(lon)
    if n_samples == 0:
        return 0.0
    if n_samples == 1:
        return compute_threat(lon[0], lat[0]) * tf

    total = 0.5 * compute_threat(lon[0], lat[0])
    for i in range(1, n_samples - 1):
        total += compute_threat(lon[i], lat[i])
    total += 0.5 * compute_threat(lon[-1], lat[-1])
    dt = tf / (n_samples - 1)
    return total * dt


@njit(cache=True)
def compute_straight_reference_threat():
    """计算起点到目标点经纬度直线轨迹的累计威胁。

    参考轨迹按 REFERENCE_N_STEPS 个点线性插值，每段时间等于
    该段大圆距离除以起始速度与目标速度的平均值。
    """
    if REFERENCE_N_STEPS < 2 or REFERENCE_SPEED <= 0.0:
        return 0.0

    total = 0.0
    previous_lon = REFERENCE_LON_START
    previous_lat = REFERENCE_LAT_START
    previous_threat = compute_threat(previous_lon, previous_lat)

    for i in range(1, REFERENCE_N_STEPS):
        fraction = i / (REFERENCE_N_STEPS - 1)
        current_lon = (
            REFERENCE_LON_START
            + fraction * (REFERENCE_LON_END - REFERENCE_LON_START)
        )
        current_lat = (
            REFERENCE_LAT_START
            + fraction * (REFERENCE_LAT_END - REFERENCE_LAT_START)
        )
        current_threat = compute_threat(current_lon, current_lat)
        segment_distance = _ground_distance(
            previous_lon, previous_lat, current_lon, current_lat
        )
        segment_time = segment_distance / REFERENCE_SPEED
        total += 0.5 * (previous_threat + current_threat) * segment_time

        previous_lon = current_lon
        previous_lat = current_lat
        previous_threat = current_threat

    return total


# 参考值只与问题配置有关，模块加载时计算一次，适应度评估中直接复用。
STRAIGHT_REFERENCE_THREAT = compute_straight_reference_threat()
if not np.isfinite(STRAIGHT_REFERENCE_THREAT) or STRAIGHT_REFERENCE_THREAT <= 0.0:
    raise ValueError("直线参考轨迹的累计威胁必须为正的有限值")


@njit(cache=True)
def normalized_threat_exposure(lon, lat, tf):
    """计算实际轨迹相对于直线参考轨迹的累计威胁。

    实际轨迹按自身飞行时间积分，再除以预先计算的直线参考轨迹
    累计威胁，得到无量纲相对威胁。
    """
    return compute_cumulative_threat(lon, lat, tf) / STRAIGHT_REFERENCE_THREAT
