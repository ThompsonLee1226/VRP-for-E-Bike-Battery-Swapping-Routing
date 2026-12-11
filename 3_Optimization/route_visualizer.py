#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Route Visualizer — draw an H3 route on Gaode (Amap) basemap tiles.

Renders any architecture's result (STGraph / SOS2-PLA / Delta-PLA / Delta-MCF /
M6 heuristic) as an interactive Amap HTML map plus a static PNG for the paper.

Usage
-----
    from route_visualizer import visualize_route
    visualize_route(result, grid_coords, snapshot_df, output_dir,
                    depot_coords=(depot_lat, depot_lon),
                    experiment_id="M3", instance_name="k20_R01")

    python route_visualizer.py --route-json runs/M3.json --ts "2025/11/05 18:00" --k 20 --region R01 --out figs/
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.ticker import MaxNLocator, ScalarFormatter

import folium
from folium import plugins as folium_plugins


# =============================================================================
# Basemap tiles (Gaode / Amap)
# =============================================================================
#: Street map.  ``{s}`` is the subdomain, ``{x}/{y}/{z}`` the standard XYZ tile
#: coordinates.  The Chinese-language Gaode raster endpoints, same ones the
#: region_partition maps use.
GAODE_STREET = ("https://webrd0{s}.is.autonavi.com/appmaptile"
                "?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}")
#: Satellite imagery.
GAODE_SAT = ("https://webst0{s}.is.autonavi.com/appmaptile"
             "?style=6&x={x}&y={y}&z={z}")
#: Road/place labels, meant to be laid over the satellite layer.
GAODE_LABEL = ("https://webst0{s}.is.autonavi.com/appmaptile"
               "?style=8&x={x}&y={y}&z={z}")
GAODE_SUBDOMAINS = ["1", "2", "3", "4"]
GAODE_ATTR = "© 高德地图 Amap"
#: Gaode tiles are GCJ-02; the default projection of our data is GCJ-02 too.
DEFAULT_COORD_SYSTEM = "gcj02"


# ─────────────────────────────────────────────────────────────────────
# Custom dark-to-light directional colormap
# ─────────────────────────────────────────────────────────────────────
# Deep purple -> blue -> teal -> bright orange -> pale gold
_ROUTE_COLORS = [
    (0.20, 0.10, 0.35),   # deep purple (start)
    (0.15, 0.35, 0.65),   # deep blue
    (0.10, 0.55, 0.70),   # teal
    (0.90, 0.55, 0.20),   # bright orange
    (0.98, 0.85, 0.45),   # pale gold (end)
]
_ROUTE_CMAP = LinearSegmentedColormap.from_list("route_direction", _ROUTE_COLORS, N=256)


# =============================================================================
# Datum conversion
# =============================================================================
def _to_gcj02(lat: float, lon: float, source: str = DEFAULT_COORD_SYSTEM):
    """Shift ``(lat, lon)`` onto the GCJ-02 datum the Gaode tiles use.

    ``source="gcj02"`` is the identity.  The conversions themselves live in
    ``region_partition/geo_utils.py``; they are imported lazily so this module
    keeps working (with a clear error) if that folder is absent.
    """
    source = (source or DEFAULT_COORD_SYSTEM).lower()
    if source in ("gcj02", "gcj-02", "amap", "gaode"):
        return float(lat), float(lon)

    here = os.path.dirname(os.path.abspath(__file__))
    rp = os.path.normpath(os.path.join(here, "..", "..", "region_partition"))
    if rp not in sys.path:
        sys.path.insert(0, rp)
    try:
        from geo_utils import to_gcj02  # type: ignore
    except Exception as exc:  # pragma: no cover - only when the folder is gone
        raise RuntimeError(
            f"coord_system={source!r} needs region_partition/geo_utils.py, "
            f"which could not be imported: {exc}"
        ) from exc
    return to_gcj02(lon, lat, source)


def _convert_coords(grid_coords: dict, source: str) -> tuple[dict, tuple]:
    """Project the whole coordinate dict onto GCJ-02 in one pass.

    Falls back to the raw table if ``region_partition`` is unavailable and the
    requested datum is the default -- a missing optional dependency must not
    cost you the figure.
    """
    try:
        return ({g: _to_gcj02(la, lo, source) for g, (la, lo) in grid_coords.items()},
                ("ok", source))
    except RuntimeError:
        if (source or DEFAULT_COORD_SYSTEM).lower() in ("gcj02", "gcj-02", "amap", "gaode"):
            return (dict(grid_coords), ("raw", source))
        raise


# =============================================================================
# Route → ordered node sequence
# =============================================================================
def _route_sequence(route, grid_coords, depot_coords):
    """Ordered ``[(h3, lat, lon, arrival, y)]`` with the depot at both ends.

    Keeps any intermediate depot returns: the model may send the vehicle back to
    the station mid-route, and drawing that as a straight line through the grid
    field would misrepresent the path.
    """
    dep = ("DEPOT", float(depot_coords[0]), float(depot_coords[1]))
    seq = []
    head = str((route[0] or {}).get("grid", "")) if route else ""
    if head != "DEPOT":
        seq.append(dep + (0.0, 0))
    for step in route or []:
        gid = str(step.get("grid", step.get("grid_id", "")))
        arr = step.get("arrival_time", float("nan"))
        y = int(step.get("y_swapped", step.get("y", 0)) or 0)
        if gid == "DEPOT":
            seq.append(dep + (arr, 0))
        elif gid in grid_coords:
            la, lo = grid_coords[gid]
            seq.append((gid, float(la), float(lo), arr, y))
    if not seq or seq[-1][0] != "DEPOT":
        seq.append(dep + (float("nan"), 0))
    return seq


def _get_route_segments(route, grid_coords, depot_coords):
    """Ordered ``((lon0, lat0), (lon1, lat1))`` segments, plus visited grid ids.

    ``x=lon, y=lat`` because the static figure is drawn in degree space.  Kept
    under its original name and signature for the static renderer.
    """
    seq = _route_sequence(route, grid_coords, depot_coords)
    segments = [((seq[k][2], seq[k][1]), (seq[k + 1][2], seq[k + 1][1]))
                for k in range(len(seq) - 1)]
    visited = [s[0] for s in seq if s[0] != "DEPOT"]
    return segments, visited


# =============================================================================
# Figure styling helpers
# =============================================================================
def _use_cjk_font():
    """Make sure CJK labels render instead of tofu boxes."""
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
                 "PingFang SC", "SimSun"):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def _route_summary(result, route, depot_coords, grid_coords, n_visited):
    """The scalar facts both renderers print, computed once."""
    swaps = sum(int(s.get("y_swapped", s.get("y", 0)) or 0) for s in route or [])
    arrivals = [s.get("arrival_time", float("nan")) for s in route or []
                if str(s.get("grid", "")) != "DEPOT"]
    arrivals = [a for a in arrivals if a is not None and np.isfinite(a)]
    return {
        "objective": result.get("objective"),
        "status": result.get("status", "UNKNOWN"),
        "n_visited": n_visited,
        "n_candidates": len(grid_coords),
        "coverage": (n_visited / len(grid_coords)) if grid_coords else float("nan"),
        "total_swaps": swaps,
        "makespan_h": result.get("summary", {}).get("makespan_hrs", float("nan")),
        "span_h": (max(arrivals) - min(arrivals)) if len(arrivals) > 1 else float("nan"),
    }


def _fmt(v, spec="%.4f", dash="—"):
    if v is None:
        return dash
    try:
        if not np.isfinite(v):
            return dash
    except TypeError:
        return dash
    return spec % v


# =============================================================================
# Interactive Amap rendering
# =============================================================================
def _base_map(center, zoom, coord_system):
    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True)
    folium.TileLayer(GAODE_STREET, name="高德街道图 Gaode Street", attr=GAODE_ATTR,
                     subdomains=GAODE_SUBDOMAINS, max_zoom=18,
                     overlay=False, control=True).add_to(m)
    folium.TileLayer(GAODE_SAT, name="高德卫星图 Gaode Satellite", attr=GAODE_ATTR,
                     subdomains=GAODE_SUBDOMAINS, max_zoom=18,
                     overlay=False, control=True).add_to(m)
    folium.TileLayer(GAODE_LABEL, name="高德注记 Gaode Labels", attr=GAODE_ATTR,
                     subdomains=GAODE_SUBDOMAINS, max_zoom=18,
                     overlay=True, control=True).add_to(m)
    return m


def _add_candidates(m, grid_coords, visited_set, group_name="候选网格 Candidate grids"):
    """Faint dots for grids the model could have served but did not."""
    layer = folium.FeatureGroup(name=group_name, show=True)
    for gid, (la, lo) in grid_coords.items():
        if gid in visited_set:
            continue
        folium.CircleMarker(
            location=(la, lo), radius=3, color="#7a7a7a", weight=1,
            fill=True, fill_color="#9e9e9e", fill_opacity=0.45,
            tooltip=f"unvisited · {gid}", popup=folium.Popup(f"<code>{gid}</code>", max_width=200),
        ).add_to(layer)
    layer.add_to(m)
    return layer


def _add_region_overlay(m, region_k, region_id, coord_system):
    """Draw the sub-region polygon, so the instance boundary is unambiguous."""
    here = os.path.dirname(os.path.abspath(__file__))
    rp = os.path.normpath(os.path.join(here, "..", "..", "region_partition"))
    if rp not in sys.path:
        sys.path.insert(0, rp)
    try:
        from region_api import load_index
        from geo_utils import h3_geojson
    except Exception as exc:  # pragma: no cover
        print(f"  [viz] region overlay skipped: {exc}")
        return False

    idx = load_index(int(region_k))
    cells = idx.cells(str(region_id))
    gj = h3_geojson(cells)  # one FeatureCollection; takes the whole cell list
    # coordinates is a list of rings (GeoJSON polygon nesting); keep that level
    # when re-projecting, or the polygon degrades into a bare ring of points and
    # Leaflet rejects it with "Invalid LatLng object".
    for feat in gj["features"]:
        feat["geometry"]["coordinates"] = [
            [list(_to_gcj02(lat, lon, coord_system)[::-1]) for lon, lat in ring]
            for ring in feat["geometry"]["coordinates"]
        ]
    folium.GeoJson(
        gj,
        name=f"子区域 {region_id} (k={region_k})",
        style_function=lambda _: {"color": "#1f6feb", "weight": 1.5,
                                  "fillColor": "#1f6feb", "fillOpacity": 0.06},
    ).add_to(m)
    return True


def _add_route_layers(m, seq, grid_coords):
    """The detour polyline, its direction arrows and the numbered stops."""
    pts = [(s[1], s[2]) for s in seq]

    # Travel direction is the colormap variable; folium draws one Polyline per
    # colour, so the leg is segmented and each piece coloured by its position
    # along the route.  A single-colour line would lose the direction cue.
    n_seg = len(pts) - 1
    for i in range(n_seg):
        folium.PolyLine(
            locations=[pts[i], pts[i + 1]],
            color=to_hex(_ROUTE_CMAP(i / max(n_seg - 1, 1))),
            weight=4.5, opacity=0.9,
            tooltip=(f"leg {i + 1}/{n_seg}" if n_seg <= 40 else None),
        ).add_to(m)

    # Arrow glyphs laid along the polyline: this is what makes "which way does
    # the vehicle go" readable at a glance, without following the colour ramp.
    line = folium.PolyLine(locations=pts, color="#000000", weight=0, opacity=0.0)
    line.add_to(m)
    try:
        folium_plugins.PolyLineTextPath(
            line, " ▶ ", repeat=True, offset=12,
            attributes={"fill": "#111111", "font-weight": "bold", "font-size": "13"},
        ).add_to(m)
    except Exception:  # pragma: no cover - plugin is cosmetic
        pass

    # Numbered stops, coloured by direction and sized by swap quantity.
    stops = folium.FeatureGroup(name="换电点 Visited stops (numbered)", show=True)
    order = 0
    max_y = max((s[4] for s in seq if s[0] != "DEPOT"), default=1) or 1
    for s in seq:
        gid, la, lo, arr, y = s
        if gid == "DEPOT":
            continue
        order += 1
        frac = (order - 1) / max(len([q for q in seq if q[0] != "DEPOT"]) - 1, 1)
        radius = 7 + 7 * (y / max_y)
        folium.CircleMarker(
            location=(la, lo), radius=radius,
            color="#1a1a1a", weight=1.5,
            fill=True, fill_color=to_hex(_ROUTE_CMAP(frac)), fill_opacity=0.95,
            tooltip=(f"#{order} · swap {y} · arrive {_fmt(arr, '%.3f')}h"),
            popup=folium.Popup(
                f"<b>stop #{order}</b><br><code>{gid}</code><br>"
                f"arrive {_fmt(arr, '%.4f')} h<br>swap {y} batteries", max_width=250),
        ).add_to(stops)
        folium.Marker(
            location=(la, lo),
            icon=folium.DivIcon(
                html=(f'<div style="font:700 12px/1.1 system-ui,sans-serif;'
                      f'color:#fff;background:#1a1a1a;border-radius:9px;'
                      f'padding:1px 5px;transform:translate(-50%,-190%);'
                      f'white-space:nowrap;box-shadow:0 1px 3px rgba(0,0,0,.4)">{order}</div>'),
                icon_size=(22, 16), icon_anchor=(11, 8)),
        ).add_to(stops)
    stops.add_to(m)

    # Depot last so it draws on top.
    dep_la, dep_lo = pts[0]
    folium.Marker(
        location=(dep_la, dep_lo),
        icon=folium.Icon(color="green", icon="bolt", prefix="fa"),
        tooltip="充电桩 Depot (子区域质心)", zorder_offset=100,
    ).add_to(m)
    return n_seg


def _add_info_panel(m, title, subtitle, summary, extra_lines):
    rows = [
        ("Objective", _fmt(summary["objective"])),
        ("Status", str(summary["status"])[:48]),
        ("Stops", f"{summary['n_visited']} / {summary['n_candidates']} "
                  f"({100 * summary['coverage']:.1f}%)" if np.isfinite(summary["coverage"]) else "—"),
        ("Swaps", str(summary["total_swaps"])),
        ("Makespan", _fmt(summary["makespan_h"], "%.3f h")),
        ("Route span", _fmt(summary["span_h"], "%.3f h")),
    ]
    body = "".join(
        f'<div style="display:flex;justify-content:space-between;gap:14px">'
        f'<span style="opacity:.7">{k}</span><b>{v}</b></div>' for k, v in rows)
    extra = "".join(f'<div style="margin-top:4px;opacity:.8">{e}</div>' for e in extra_lines)
    html = f"""
    <div style="position:fixed;top:12px;left:12px;z-index:9999;background:rgba(255,255,255,.94);
                border:1px solid #d0d0d0;border-radius:9px;padding:11px 14px;min-width:245px;
                font:12px/1.55 system-ui,-apple-system,'Segoe UI',sans-serif;color:#1a1a1a;
                box-shadow:0 2px 10px rgba(0,0,0,.18)">
      <div style="font-weight:700;font-size:13px;margin-bottom:1px">{title}</div>
      <div style="opacity:.65;margin-bottom:7px">{subtitle}</div>
      {body}{extra}
      <div style="margin-top:8px;padding-top:6px;border-top:1px solid #e6e6e6;
                  display:flex;align-items:center;gap:7px;opacity:.75">
        <span style="display:inline-block;width:62px;height:8px;border-radius:4px;
                     background:linear-gradient(90deg,#331a59,#2659a6,#1a8cb3,#e68c33,#fad973)"></span>
        <span>出发 Start → 结束 End</span>
      </div>
    </div>"""
    m.get_root().html.add_child(folium.Element(html))


def write_amap(
    result, grid_coords, output_dir, *,
    depot_coords=None, experiment_id="", instance_name="",
    coord_system=DEFAULT_COORD_SYSTEM, region_k=None, region_id=None,
    ts=None, C_max=20, vehicle_speed_kmh=30.0, swap_time_c=0.02,
    zoom=None,
) -> str | None:
    """Render the interactive Gaode map.  Returns the saved .html path."""
    route = result.get("route", [])
    if not route:
        return None

    coords, (mode, source) = _convert_coords(grid_coords, coord_system)
    if depot_coords is None:
        depot_coords = (float(np.mean([c[0] for c in coords.values()])),
                        float(np.mean([c[1] for c in coords.values()])))
    else:
        depot_coords = _to_gcj02(depot_coords[0], depot_coords[1], coord_system)

    seq = _route_sequence(route, coords, depot_coords)
    if len(seq) < 2:
        return None

    lats = [s[1] for s in seq] + [c[0] for c in coords.values()]
    lons = [s[2] for s in seq] + [c[1] for c in coords.values()]
    center = ((min(lats) + max(lats)) / 2.0, (min(lons) + max(lons)) / 2.0)
    span_lat = max(lats) - min(lats)
    span_lon = max(lons) - min(lons)
    # ~0.01 deg/px at these zooms; cap the zoom so a 2-cell region does not
    # open on a rooftop.
    auto_zoom = int(np.clip(np.log2(360.0 / max(span_lon, span_lat, 1e-4)) - 1.45, 11, 17))
    m = _base_map(center, zoom or auto_zoom, source)

    if region_k is not None and region_id:
        _add_region_overlay(m, region_k, region_id, coord_system)

    visited = {s[0] for s in seq if s[0] != "DEPOT"}
    _add_candidates(m, coords, visited)
    n_seg = _add_route_layers(m, seq, coords)

    summary = _route_summary(result, route, depot_coords, coords, len(visited))
    extra = [f"实例 Instance: <b>k{region_k}_{region_id}</b>" if region_id else "实例 Instance: 全区域 full",
             f"时刻 Hour: <b>{ts}</b>" if ts else "",
             f"坐标系 Datum: {source} ({'raw, no shift' if mode == 'raw' else mode})",
             f"路径段 Legs: {n_seg}"]
    title = f"换电路径 Route — {experiment_id}"
    subtitle = instance_name or "—"
    _add_info_panel(m, title, subtitle, summary, [e for e in extra if e])

    m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]])
    folium.LayerControl(collapsed=False).add_to(m)

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{experiment_id}_{instance_name}_route.html")
    m.save(save_path)
    return save_path


# =============================================================================
# Static figure (paper)
# =============================================================================
def write_png(
    result, grid_coords, output_dir, *,
    depot_coords=None, experiment_id="", instance_name="",
    coord_system=DEFAULT_COORD_SYSTEM, region_k=None, region_id=None, ts=None,
    C_max=20, dpi=200, figsize=(13, 11), note=None,
) -> str | None:
    """Static route figure for the paper.  Degrees, not tiles -- prints clean.

    ``note`` appends one title line.  A single-policy plot otherwise shows the
    route but not what the route was worth; callers use this to carry the
    policy's own evaluation (DES quality / paired delta) onto the figure.
    """
    route = result.get("route", [])
    if not route:
        return None

    coords, (mode, source) = _convert_coords(grid_coords, coord_system)
    if depot_coords is None:
        depot_coords = (float(np.mean([c[0] for c in coords.values()])),
                        float(np.mean([c[1] for c in coords.values()])))
    else:
        depot_coords = _to_gcj02(depot_coords[0], depot_coords[1], coord_system)

    seq = _route_sequence(route, coords, depot_coords)
    segments, visited = _get_route_segments(route, coords, depot_coords)
    if not segments:
        return None

    _use_cjk_font()
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

    # 1) candidate grids the route passed by
    unvisited = [(c[1], c[0]) for g, c in coords.items() if g not in set(visited)]
    if unvisited:
        ax.scatter([p[0] for p in unvisited], [p[1] for p in unvisited],
                   c="#c8c8c8", s=14, alpha=0.6, zorder=0,
                   label=f"未访问候选网格 unvisited ({len(unvisited)})")

    # 2) the detour path, dark -> light
    n_seg = len(segments)
    lc = LineCollection(segments, cmap=_ROUTE_CMAP,
                        array=np.linspace(0.0, 1.0, n_seg),
                        linewidths=2.8, zorder=2, alpha=0.9)
    ax.add_collection(lc)

    # 3) direction arrows
    for k in range(0, n_seg, max(1, n_seg // 10)):
        (x0, y0), (x1, y1) = segments[k]
        dx, dy = x1 - x0, y1 - y0
        if np.hypot(dx, dy) < 1e-9:
            continue
        ax.annotate("", xy=(x0 + 0.55 * dx, y0 + 0.55 * dy),
                    xytext=(x0 + 0.45 * dx, y0 + 0.45 * dy),
                    arrowprops=dict(arrowstyle="-|>", color=_ROUTE_CMAP(k / max(n_seg - 1, 1)),
                                    lw=1.8, alpha=0.95), zorder=5)

    # 4) numbered visited stops
    for vi, (gid, la, lo, arr, y) in enumerate(
            [s for s in seq if s[0] != "DEPOT"]):
        frac = vi / max(len(visited) - 1, 1)
        ax.scatter(lo, la, c=[_ROUTE_CMAP(frac)], s=110, edgecolors="#222222",
                   linewidths=1.3, zorder=4)
        ax.annotate(f"{vi + 1}", (lo, la), textcoords="offset points", xytext=(8, 7),
                    fontsize=8, fontweight="bold", color="#222222", zorder=6)
        ax.annotate(f"{y}", (lo, la), textcoords="offset points", xytext=(8, -12),
                    fontsize=7, color="#555555", zorder=6)

    # 5) depot
    dep_la, dep_lo = depot_coords
    ax.scatter(dep_lo, dep_la, c="#2ecc71", s=300, marker="s",
               edgecolors="#1a7a3a", linewidths=2.0, zorder=5, label="充电桩 Depot")

    # 6) colour bar
    sm = plt.cm.ScalarMappable(cmap=_ROUTE_CMAP, norm=plt.Normalize(0, max(n_seg, 1)))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.62, pad=0.02)
    cbar.set_label("行驶方向 route direction (深→浅 = 出发→结束)", fontsize=10)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["出发 Start", "结束 End"])

    summary = _route_summary(result, route, depot_coords, coords, len(visited))
    scope = f"k{region_k} {region_id}" if region_id else "全区域 full"
    ax.set_title(
        f"换电路径 Route — {experiment_id} | {instance_name}\n"
        f"实例 {scope} | {ts or '—'} | 到访 {summary['n_visited']}/{summary['n_candidates']} "
        f"({100 * summary['coverage']:.0f}%) | 换电 {summary['total_swaps']}/{C_max} | "
        f"Obj={_fmt(summary['objective'])} | {summary['status']}"
        + (f"\n{note}" if note else ""),
        fontsize=12, fontweight="bold", linespacing=1.4)

    ax.set_xlabel("经度 Longitude (°, %s)" % source, fontsize=10)
    ax.set_ylabel("纬度 Latitude (°, %s)" % source, fontsize=10)
    # Degrees at this latitude span a narrow range, so matplotlib's default is
    # to factor out an offset ("+1.038e2") -- unreadable in a paper figure.
    for axis in (ax.xaxis, ax.yaxis):
        fmt = ScalarFormatter(useOffset=False)
        fmt.set_scientific(False)
        axis.set_major_formatter(fmt)
        axis.set_major_locator(MaxNLocator(nbins=7, prune=None))
    ax.grid(True, alpha=0.22, linestyle="--")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.92)

    lons = [c[1] for c in coords.values()]
    lats = [c[0] for c in coords.values()]
    if lons and lats:
        pad = 0.06
        dx = max(max(lons) - min(lons), 1e-4)
        dy = max(max(lats) - min(lats), 1e-4)
        ax.set_xlim(min(lons) - dx * pad, max(lons) + dx * pad)
        ax.set_ylim(min(lats) - dy * pad, max(lats) + dy * pad)
        # true metres: without this, hexagons look squashed by cos(lat)
        ax.set_aspect(1.0 / max(np.cos(np.radians(float(np.mean(lats)))), 1e-6))

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{experiment_id}_{instance_name}_route.png")
    fig.savefig(save_path, dpi=dpi, facecolor="white", edgecolor="none")
    plt.close(fig)
    return save_path


# =============================================================================
# Multi-method comparison (policy_comparison output)
# =============================================================================
#: Fixed colour per method so the same arm looks the same in every figure.
_METHOD_COLORS = {
    "NONE": "#9e9e9e",
    "P1": "#8c564b", "P2": "#7f7f7f", "P3": "#bcbd22", "P4": "#17becf",
    "P5": "#e377c2", "P6": "#9467bd", "P7": "#e8a33d",
    "M1": "#d62728", "M6": "#2ca02c",
}
#: Our arms draw thicker so they read as the subject of the comparison.
_OURS = ("M1", "M6")


def _method_color(name):
    return _METHOD_COLORS.get(name, "#444444")


def write_comparison_amap(
    routes, grid_coords, output_dir, *,
    stats=None, depot_coords=None, experiment_id="policy_cmp", instance_name="",
    coord_system=DEFAULT_COORD_SYSTEM, region_k=None, region_id=None, ts=None,
) -> str | None:
    """All methods' routes on one Amap map, one toggleable layer per method.

    Every arm is drawn from the same candidate set and the same depot, so the
    layer control is a like-for-like visual comparison rather than a set of
    separate figures.
    """
    coords, (mode, source) = _convert_coords(grid_coords, coord_system)
    if not coords:
        return None
    if depot_coords is None:
        depot_coords = (float(np.mean([c[0] for c in coords.values()])),
                        float(np.mean([c[1] for c in coords.values()])))
    else:
        depot_coords = _to_gcj02(depot_coords[0], depot_coords[1], coord_system)

    # Frame on the union of the candidate set and every route's stops: a route
    # can detour outside the candidate hull, and fit_bounds at the end is what
    # actually sets the view (the initial zoom is only a fallback).
    frame = list(coords.values())
    for name in routes:
        frame += [s[1:] for s in _route_sequence(routes[name], coords, depot_coords)]
    lats = [p[0] for p in frame]
    lons = [p[1] for p in frame]
    center = ((min(lats) + max(lats)) / 2.0, (min(lons) + max(lons)) / 2.0)
    m = _base_map(center, 15, source)

    if region_k is not None and region_id:
        _add_region_overlay(m, region_k, region_id, coord_system)

    _add_candidates(m, coords, set())

    # Draw the benchmarks first so our arms sit on top of them.
    order = sorted(routes, key=lambda n: (n in _OURS, n))
    drawn = []
    for name in order:
        seq = _route_sequence(routes[name], coords, depot_coords)
        if len(seq) < 2:
            continue
        pts = [(s[1], s[2]) for s in seq]
        weight = 5.5 if name in _OURS else 3.0
        folium.PolyLine(pts, color=_method_color(name), weight=weight,
                        opacity=0.92 if name in _OURS else 0.7,
                        tooltip=name).add_to(m)
        drawn.append(name)

    # Numbered stops only for our arms: 10 methods x 15 stops of labels is noise.
    for name in _OURS:
        if name not in routes:
            continue
        seq = _route_sequence(routes[name], coords, depot_coords)
        stop_layer = folium.FeatureGroup(name=f"{name} 换电点 stops", show=False)
        for i, (gid, la, lo, arr, y) in enumerate([s for s in seq if s[0] != "DEPOT"], 1):
            folium.CircleMarker(
                location=(la, lo), radius=5, color=_method_color(name), weight=1.5,
                fill=True, fill_color=_method_color(name), fill_opacity=0.9,
                tooltip=f"{name} #{i} · swap {y}",
            ).add_to(stop_layer)
        stop_layer.add_to(m)

    dep_la, dep_lo = depot_coords
    folium.Marker(location=(dep_la, dep_lo),
                  icon=folium.Icon(color="green", icon="bolt", prefix="fa"),
                  tooltip="充电桩 Depot").add_to(m)

    # Summary table: the point of the figure is the ranking, so print it on the map.
    rows = []
    for name in sorted(routes, key=lambda n: (n in _OURS, n)):
        s = (stats or {}).get(name, {})
        q = s.get("quality")
        d = s.get("delta")
        ci = s.get("ci")
        verdict = ""
        try:
            verdict = ("REAL" if abs(float(d)) > float(ci) else "ns") if d is not None and ci else ""
        except (TypeError, ValueError):
            verdict = ""
        rows.append(
            f'<tr><td style="padding-right:9px;font-weight:{"700" if name in _OURS else "400"};'
            f'color:{_method_color(name)}">{name}</td>'
            f'<td style="text-align:right">{s.get("stops", "—")}</td>'
            f'<td style="text-align:right">{s.get("swaps", "—")}</td>'
            f'<td style="text-align:right">{_fmt(q, "%.3f")}</td>'
            f'<td style="text-align:right">{_fmt(d, "%+.3f")}</td>'
            f'<td style="text-align:right;opacity:.6">{verdict}</td></tr>')
    html = f"""
    <div style="position:fixed;top:12px;left:12px;z-index:9999;background:rgba(255,255,255,.94);
                border:1px solid #d0d0d0;border-radius:9px;padding:11px 14px;
                font:12px/1.5 system-ui,-apple-system,'Segoe UI',sans-serif;color:#1a1a1a;
                box-shadow:0 2px 10px rgba(0,0,0,.18)">
      <div style="font-weight:700;font-size:13px">{experiment_id} — 方法路径对比</div>
      <div style="opacity:.65;margin-bottom:7px">{instance_name} · {ts or ''}</div>
      <table style="border-collapse:collapse">
        <tr style="opacity:.6"><th style="text-align:left">method</th>
        <th style="text-align:right">stops</th><th style="text-align:right">swaps</th>
        <th style="text-align:right">DES qual</th><th style="text-align:right">Δ</th><th></th></tr>
        {''.join(rows)}
      </table>
      <div style="margin-top:7px;opacity:.6">{len(drawn)} routes · 图层面板可逐条开关</div>
    </div>"""
    m.get_root().html.add_child(folium.Element(html))
    folium.LayerControl(collapsed=True).add_to(m)
    m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]])

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{experiment_id}_{instance_name}_compare.html")
    m.save(path)
    return path


def write_comparison_png(
    routes, grid_coords, output_dir, *, stats=None, depot_coords=None,
    experiment_id="policy_cmp", instance_name="", coord_system=DEFAULT_COORD_SYSTEM,
    region_k=None, region_id=None, ts=None, dpi=160, ncols=4,
) -> str | None:
    """Small multiples: one panel per method, shared axes, for the paper."""
    names = [n for n in sorted(routes, key=lambda n: (n in _OURS, n))
             if len(_route_sequence(routes[n], grid_coords, depot_coords)) >= 2]
    if not names:
        return None
    _use_cjk_font()
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.0 * nrows),
                             constrained_layout=True, squeeze=False)
    all_lons = [c[1] for c in grid_coords.values()]
    all_lats = [c[0] for c in grid_coords.values()]
    pad = 0.06
    dx = max(max(all_lons) - min(all_lons), 1e-4)
    dy = max(max(all_lats) - min(all_lats), 1e-4)
    aspect = 1.0 / max(np.cos(np.radians(float(np.mean(all_lats)))), 1e-6)

    for ax, name in zip(axes.ravel(), names):
        seq = _route_sequence(routes[name], grid_coords, depot_coords)
        segments, visited = _get_route_segments(routes[name], grid_coords, depot_coords)
        ax.scatter(all_lons, all_lats, c="#d8d8d8", s=8, alpha=0.7, zorder=0)
        n_seg = len(segments)
        ax.add_collection(LineCollection(
            segments, cmap=_ROUTE_CMAP, array=np.linspace(0, 1, n_seg),
            linewidths=2.2, zorder=2, alpha=0.9))
        vi = 0
        for gid, la, lo, arr, y in seq:
            if gid == "DEPOT":
                continue
            vi += 1
            ax.scatter(lo, la, c=[_ROUTE_CMAP(vi / max(len(visited), 1))], s=34,
                       edgecolors="#222", linewidths=0.7, zorder=3)
        ax.scatter(depot_coords[1], depot_coords[0], c="#2ecc71", s=95, marker="s",
                   edgecolors="#1a7a3a", linewidths=1.4, zorder=4)
        s = (stats or {}).get(name, {})
        d, ci = s.get("delta"), s.get("ci")
        tag = ""
        try:
            tag = (" REAL" if abs(float(d)) > float(ci) else " ns") if d is not None and ci else ""
        except (TypeError, ValueError):
            tag = ""
        ax.set_title(f"{name}  ·  {s.get('stops', len(visited))} stops / "
                     f"{s.get('swaps', '—')} swaps\n"
                     f"DES={_fmt(s.get('quality'), '%.2f')}  Δ={_fmt(d, '%+.3f')}{tag}",
                     fontsize=9, color=_method_color(name),
                     fontweight="700" if name in _OURS else "400", linespacing=1.35)
        ax.set_xlim(min(all_lons) - dx * pad, max(all_lons) + dx * pad)
        ax.set_ylim(min(all_lats) - dy * pad, max(all_lats) + dy * pad)
        ax.set_aspect(aspect)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(_method_color(name) if name in _OURS else "#cccccc")
            spine.set_linewidth(2.0 if name in _OURS else 0.8)

    for ax in axes.ravel()[len(names):]:
        ax.axis("off")

    scope = f"k{region_k} {region_id}" if region_id else "全区域 full"
    fig.suptitle(f"{experiment_id} — 路径对比 / route comparison | {scope} | {ts or ''}",
                 fontsize=13, fontweight="bold")
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{experiment_id}_{instance_name}_compare.png")
    fig.savefig(path, dpi=dpi, facecolor="white", edgecolor="none")
    plt.close(fig)
    return path


def visualize_comparison(routes, grid_coords, output_dir, **kwargs):
    """Interactive Amap comparison plus the static small-multiple figure."""
    html_path = png_path = None
    try:
        html_path = write_comparison_amap(routes, grid_coords, output_dir, **kwargs)
    except Exception as exc:
        print(f"  [viz] comparison map failed: {exc}")
    try:
        png_path = write_comparison_png(routes, grid_coords, output_dir, **kwargs)
    except Exception as exc:
        print(f"  [viz] comparison figure failed: {exc}")
    return html_path, png_path


# =============================================================================
# Unified entry point
# =============================================================================
def visualize_route(
    result: dict,
    grid_coords: dict,
    snapshot_df=None,
    output_dir: str = ".",
    *,
    depot_coords: tuple = None,
    experiment_id: str = "",
    instance_name: str = "",
    vehicle_speed_kmh: float = 30.0,
    swap_time_c: float = 0.02,
    C_max: int = 20,
    dpi: int = 200,
    figsize: tuple = (13, 11),
    coord_system: str = DEFAULT_COORD_SYSTEM,
    interactive: bool = True,
    make_png: bool = True,
    region_k: int = None,
    region_id: str = None,
    ts: str = None,
    note: str = None,
    verbose: bool = False,
) -> str | None:
    """Draw an optimised route on Gaode (Amap) tiles plus a static figure.

    Drop-in for the previous signature: the four original positional arguments
    and every existing keyword still behave as before.  Every ``main_*.py``
    returns the same result dict, so this renders STGraph / SOS2-PLA /
    Delta-PLA / Delta-MCF / M6 identically.

    Parameters
    ----------
    result : dict
        ``result["route"]`` = list of ``{"grid", "arrival_time", "y_swapped"}``.
    grid_coords : dict
        h3 -> (latitude, longitude).  Normally the *active* (geo-fenced) grids,
        so the unvisited dots are the ones the model could actually have served.
    snapshot_df : pd.DataFrame, optional
        Accepted for call-site compatibility; the background is taken from
        ``grid_coords`` instead.
    coord_system : str
        ``"gcj02"`` (default, plotted as-is on Gaode tiles) or ``"wgs84"`` /
        ``"bd09"`` (converted first).
    interactive / make_png : bool
        Which artefacts to emit.
    region_k / region_id / ts : optional
        Recorded on the map and used to draw the sub-region boundary.
    note : str, optional
        One extra line under the static figure's title -- typically the
        method's own evaluation, e.g. ``"DES 410.009  Δ vs NONE +1.773±0.043 REAL"``.

    Returns
    -------
    str or None
        The HTML path when ``interactive``, else the PNG path; ``None`` if the
        route is empty.
    """
    route = result.get("route", [])
    if not route:
        return None

    html_path = png_path = None
    if interactive:
        html_path = write_amap(
            result, grid_coords, output_dir, depot_coords=depot_coords,
            experiment_id=experiment_id, instance_name=instance_name,
            coord_system=coord_system, region_k=region_k, region_id=region_id,
            ts=ts, C_max=C_max, vehicle_speed_kmh=vehicle_speed_kmh,
            swap_time_c=swap_time_c)
    if make_png:
        try:
            png_path = write_png(
                result, grid_coords, output_dir, depot_coords=depot_coords,
                experiment_id=experiment_id, instance_name=instance_name,
                coord_system=coord_system, region_k=region_k, region_id=region_id,
                ts=ts, C_max=C_max, dpi=dpi, figsize=figsize, note=note)
        except Exception as exc:
            if verbose:
                print(f"  [viz] static figure skipped: {exc}")

    return html_path or png_path


# =============================================================================
# CLI: re-plot a saved route without re-solving
# =============================================================================
def _load_route_json(path, metrics_path=None):
    """Read a saved route: ``export_experiment_result``'s route.csv, or a JSON.

    ``metrics_path`` (optional) supplies objective/status so the re-plotted map
    carries the same header as the one produced during the run.
    """
    meta = {}
    if metrics_path and os.path.exists(metrics_path):
        with open(metrics_path, encoding="utf-8") as fh:
            m = json.load(fh)
        meta = {"objective": m.get("objective_value"),
                "status": m.get("solve_status", "UNKNOWN"),
                "summary": {"makespan_hrs": m.get("makespan_hrs", float("nan"))}}

    def _entry(g, t, y):
        return {"grid": g, "arrival_time": float(t) if t not in (None, "") else float("nan"),
                "y_swapped": int(float(y)) if y not in (None, "") else 0}

    if str(path).lower().endswith(".csv"):
        import csv as _csv
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rows = list(_csv.DictReader(fh))
        route = [_entry(r.get("grid"), r.get("arrival_time"), r.get("y_swapped", 0))
                 for r in rows]
        return {"route": route, "objective": meta.get("objective"),
                "status": meta.get("status", "loaded from csv"),
                "summary": meta.get("summary", {})}

    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        for k, v in meta.items():
            data.setdefault(k, v)
        return data
    route = [_entry(r.get("grid"), r.get("arrival_time", r.get("arrival")),
                    r.get("y_swapped", r.get("y", 0))) for r in data]
    return {"route": route, **meta, "status": meta.get("status", "loaded from json")}


def _replot_from_prediction(args):
    """Rebuild grid_coords from the prediction file so the CLI needs no snapshot dump."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from Pre_Process import (prepare_optimize_inputs, extract_grid_coordinates,
                             DEFAULT_PREDICTION_FILE, resolve_region_depot)
    grids, _, snap = prepare_optimize_inputs(
        args.prediction or DEFAULT_PREDICTION_FILE, target_datetime=args.ts,
        region_k=args.k, region_id=args.region)
    coords = extract_grid_coordinates(snap)
    depot = None
    if args.depot:
        depot = tuple(float(x) for x in args.depot.split(","))
    elif args.region:
        depot = resolve_region_depot(args.k, args.region)
    return coords, depot, len(grids)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Plot a saved route on Gaode (Amap) tiles.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python route_visualizer.py --route-json r.json --ts "2025/11/05 18:00" --k 20 --region R01
  python route_visualizer.py --route-json r.json --ts "2025/10/25 07:00" --coord wgs84
""")
    ap.add_argument("--route-json", required=True,
                    help="route file: export_experiment_result's route.csv, or a "
                         "[{grid, arrival_time, y}] / result-dict JSON")
    ap.add_argument("--metrics", default=None,
                    help="optional *_metrics.json beside the route, for the objective/status header")
    ap.add_argument("--ts", default="2025/11/05 18:00", help="snapshot hour")
    ap.add_argument("--prediction", default=None, help="prediction CSV (default: the training one)")
    ap.add_argument("--k", type=int, default=None, help="partition granularity")
    ap.add_argument("--region", default=None, help="sub-region id, e.g. R01")
    ap.add_argument("--coord", default=DEFAULT_COORD_SYSTEM,
                    choices=["gcj02", "wgs84", "bd09"], help="input datum")
    ap.add_argument("--depot", default=None, help="'lat,lon'; default: region centroid / grid centroid")
    ap.add_argument("--out", default="figs", help="output directory")
    ap.add_argument("--name", default=None, help="instance name for the filename")
    ap.add_argument("--no-png", action="store_true", help="skip the static figure")
    args = ap.parse_args(argv)

    result = _load_route_json(args.route_json, args.metrics)
    coords, depot, n = _replot_from_prediction(args)
    tag = args.name or (f"k{args.k}_{args.region}" if args.region else "full")
    path = visualize_route(
        result, coords, None, args.out, depot_coords=depot,
        experiment_id="route", instance_name=tag, coord_system=args.coord,
        region_k=args.k, region_id=args.region, ts=args.ts,
        make_png=not args.no_png, verbose=True)
    print(f"grids={n}  depot={depot}")
    print(f"[write] {path}" if path else "[skip] empty route")
    return 0 if path else 1


if __name__ == "__main__":
    raise SystemExit(main())
