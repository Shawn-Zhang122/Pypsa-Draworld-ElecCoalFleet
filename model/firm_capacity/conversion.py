#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Weather -> capacity factor conversion for ERA5 hourly fields.

Conventions
-----------
- Times are UTC. Radiation (ssrd, fdir) at timestamp t is the 1-hour
  accumulation over [t-1h, t] (ERA5 / atlite convention); geometry is
  therefore integrated with sub-steps inside that hour.
- Arrays are shaped (time, cell). lat/lon are 1-D per cell.
- Capacity factors are relative to nameplate as reported in Chinese
  statistics; a per-province calibration factor is applied downstream.
"""

from __future__ import annotations
import numpy as np


# ============================================================
# 1. Solar geometry (NOAA general solar position)
# ============================================================

N_SUB = 6                     # sub-steps per hour for geometry integration


def _sun_vector(t_utc: np.ndarray, lat: np.ndarray, lon: np.ndarray):
    """
    t_utc : datetime64 array (T,)
    lat, lon : degrees, (N,)
    returns sx (east), sy (north), sz (up) unit sun vector, each (T, N)
    """
    t = t_utc.astype("datetime64[s]")
    doy = (t.astype("datetime64[D]") - t.astype("datetime64[Y]")).astype(int) + 1
    hour = (t - t.astype("datetime64[D]")).astype(float) / 3600.0

    g = 2 * np.pi / 365.0 * (doy - 1 + (hour - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
            - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))

    tst = hour[:, None] * 60 + eqt[:, None] + 4 * lon[None, :]     # minutes
    ha = np.deg2rad(tst / 4 - 180)
    phi = np.deg2rad(lat)[None, :]
    d = decl[:, None]

    sz = np.sin(phi) * np.sin(d) + np.cos(phi) * np.cos(d) * np.cos(ha)
    sz = np.clip(sz, -1, 1)
    # azimuth from north, clockwise
    az = np.arctan2(np.sin(ha), np.cos(ha) * np.sin(phi) - np.tan(d) * np.cos(phi)) + np.pi
    sin_z = np.sqrt(1 - sz ** 2)
    return sin_z * np.sin(az), sin_z * np.cos(az), sz


def extraterrestrial(t_utc: np.ndarray) -> np.ndarray:
    doy = (t_utc.astype("datetime64[D]") - t_utc.astype("datetime64[Y]")).astype(int) + 1
    return 1361.0 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365.0))


# ============================================================
# 2. PV
# ============================================================

PV_SYSTEM_LOSS = 0.86          # soiling, mismatch, wiring, inverter
PV_DC_AC = 1.2                 # clip at 1/PV_DC_AC of DC nameplate
PV_GAMMA = -0.0040             # 1/K
PV_NOCT_K = 25.0 / 800.0       # (NOCT-20)/800, NOCT = 45 C
ALBEDO = 0.2


def fixed_tilt(lat: np.ndarray) -> np.ndarray:
    """Utility fixed racks in China: close to annual optimum, ~0.76*lat + 3."""
    return np.clip(0.76 * np.abs(lat) + 3.1, 10, 45)


def _orientation(mode: str, sx, sy, sz, lat, gcr=0.35, max_rot=60.0):
    """Surface normal (nx, ny, nz) for each sub-step, shape like sx."""
    if mode in ("fixed", "rooftop"):
        beta = np.deg2rad(fixed_tilt(lat) if mode == "fixed" else np.full_like(lat, 15.0))
        beta = np.broadcast_to(beta[None, :], sx.shape)
        return np.zeros_like(sx), -np.sin(beta), np.cos(beta)       # facing south

    if mode == "tracker":
        # horizontal N-S single axis with backtracking (Anderson & Mikofski 2020)
        w = np.arctan2(sx, np.maximum(sz, 1e-6))
        c = np.abs(np.cos(w)) / gcr
        corr = np.where(c < 1, -np.sign(w) * np.arccos(np.clip(c, 0, 1)), 0.0)
        w = np.clip(w + corr, -np.deg2rad(max_rot), np.deg2rad(max_rot))
        return np.sin(w), np.zeros_like(w), np.cos(w)

    raise ValueError(mode)


def pv_cf(t_end_utc, lat, lon, ssrd, fdir, t2m, mode="fixed") -> np.ndarray:
    """
    t_end_utc : (T,) hour-ending timestamps
    ssrd, fdir: (T, N) J m-2 over the preceding hour
    t2m       : (T, N) K, representative of the hour
    returns CF (T, N) relative to DC nameplate
    """
    T, N = ssrd.shape
    ghi = np.maximum(ssrd, 0) / 3600.0
    bh = np.clip(fdir / 3600.0, 0, None)
    bh = np.minimum(bh, ghi)
    dh = ghi - bh

    sub = (np.arange(N_SUB) + 0.5) / N_SUB
    t_sub = (t_end_utc.astype("datetime64[s]")[:, None]
             - ((1 - sub) * 3600).astype("timedelta64[s]")[None, :]).ravel()
    sx, sy, sz = (a.reshape(T, N_SUB, N) for a in _sun_vector(t_sub, lat, lon))
    nx, ny, nz = _orientation(mode, sx, sy, sz, lat)

    up = sz > 0
    cos_z = np.where(up, sz, 0).mean(1)                                   # (T, N)
    cos_i = np.where(up, np.maximum(sx * nx + sy * ny + sz * nz, 0), 0).mean(1)
    sky_vf = np.where(up, (1 + nz) / 2, 0).sum(1) / np.maximum(up.sum(1), 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        rb = np.where(cos_z > 1e-3, cos_i / cos_z, 0)
    rb = np.clip(rb, 0, 8)

    # Hay-Davies diffuse transposition
    i0h = extraterrestrial(t_end_utc)[:, None] * cos_z
    with np.errstate(divide="ignore", invalid="ignore"):
        ai = np.where(i0h > 1, np.clip(bh / i0h, 0, 1), 0)
    poa = bh * rb + dh * (ai * rb + (1 - ai) * sky_vf) + ghi * ALBEDO * (1 - sky_vf)

    t_cell = (t2m - 273.15) + PV_NOCT_K * poa
    p = poa / 1000.0 * (1 + PV_GAMMA * (t_cell - 25)) * PV_SYSTEM_LOSS
    return np.clip(p, 0, 1 / PV_DC_AC).astype(np.float32)


# ============================================================
# 3. Wind
# ============================================================

RHO0 = 1.225

WIND_SPECS = {
    #             specific power W/m2, availability x wake x electrical
    "onwind":  dict(sp=300.0, loss=0.90, cut_in=3.0, cut_out=25.0),
    "offwind": dict(sp=360.0, loss=0.88, cut_in=3.0, cut_out=25.0),
}


def _farm_curve(sp: float, cut_in: float, cut_out: float, cp: float = 0.42):
    """
    Generic normalised turbine curve from specific power, smoothed with a
    speed-dependent Gaussian (sigma = 0.6 + 0.2 v) to represent a multi-turbine
    farm (Staffell & Pfenninger 2016; Norgaard & Holttinen 2004).
    """
    v_r = (2 * sp / (RHO0 * cp)) ** (1 / 3)
    v = np.arange(0, 40.01, 0.05)
    p = np.clip((v ** 3 - cut_in ** 3) / (v_r ** 3 - cut_in ** 3), 0, 1)
    p[(v < cut_in) | (v >= cut_out)] = 0

    out = np.empty_like(p)
    for k, vk in enumerate(v):
        s = 0.6 + 0.2 * vk
        w = np.exp(-0.5 * ((v - vk) / s) ** 2)
        out[k] = (w * p).sum() / w.sum()
    return v, out


_CURVES = {k: _farm_curve(s["sp"], s["cut_in"], s["cut_out"]) for k, s in WIND_SPECS.items()}


def air_density(height_m: np.ndarray, t2m_k: np.ndarray) -> np.ndarray:
    """Hub-height (~100 m above ground) density from surface height + 2 m temperature."""
    z = height_m + 100.0
    p = 101325.0 * (1 - 2.25577e-5 * np.clip(z, -100, 8000)) ** 5.25588
    return p / (287.05 * (t2m_k - 0.65))


def wind_cf(ws100, rho, tech="onwind", speed_scale=1.0) -> np.ndarray:
    """ws100, rho: (T, N); speed_scale: scalar or (N,) calibration factor."""
    v_eq = ws100 * speed_scale * (rho / RHO0) ** (1 / 3)
    v, curve = _CURVES[tech]
    return (np.interp(v_eq, v, curve) * WIND_SPECS[tech]["loss"]).astype(np.float32)
