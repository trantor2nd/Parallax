"""Zero-Leakage Dual-View RGB-D Perception & Surface Extraction.

Converts VLM 2D grounding (bbox_2d / point_2d in normalized 0..1000 coords) plus
calibrated RGB-D observations (`agentview` and optional `eye_in_hand`) into clean
3D target surface point clouds, centroids, extents, and outward surface normals.

NO simulator object poses or ground-truth instance masks are used anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .geometry import estimate_point_cloud_normals
from .sensor_contract import CameraView, SensorFrame


@dataclass(frozen=True)
class GroundedSurface:
    """Metric 3D surface geometry reconstructed strictly from RGB-D sensor readings."""

    label: str
    bbox_norm: tuple[float, float, float, float]
    point_norm: tuple[float, float]
    mask_primary: np.ndarray  # (H, W) bool on primary view
    points_world: np.ndarray  # (N, 3) float64 world meters
    colors_rgb: np.ndarray  # (N, 3) uint8
    normals_world: np.ndarray  # (M, 3) outward normals corresponding to normal_points
    normal_points_world: np.ndarray  # (M, 3)
    center: np.ndarray  # (3,) robust center
    low: np.ndarray  # (3,) 2.5% quantile
    high: np.ndarray  # (3,) 97.5% quantile
    dominant_normal: np.ndarray  # (3,) unit mean outward normal
    support_z: float  # estimated local support plane z around object

    @property
    def span(self) -> np.ndarray:
        return np.maximum(self.high - self.low, 0.002)

    @property
    def xy_span(self) -> float:
        return float(max(self.span[0], self.span[1]))


def parse_box_and_point(item: dict) -> tuple[tuple[float, float, float, float], tuple[float, float]]:
    if not isinstance(item, dict) or "bbox_2d" not in item:
        raise ValueError("Expected dict with 'bbox_2d'")
    box = np.asarray(item["bbox_2d"], dtype=np.float64).reshape(4)
    if not np.isfinite(box).all():
        raise ValueError("Non-finite bbox_2d")
    x0, y0, x1, y1 = float(np.clip(box[0], 0, 1000)), float(np.clip(box[1], 0, 1000)), float(np.clip(box[2], 0, 1000)), float(np.clip(box[3], 0, 1000))
    if x1 <= x0:
        x0, x1 = max(0.0, min(x0, x1) - 10.0), min(1000.0, max(x0, x1) + 10.0)
    if y1 <= y0:
        y0, y1 = max(0.0, min(y0, y1) - 10.0), min(1000.0, max(y0, y1) + 10.0)
    if item.get("point_2d") is not None:
        pt = np.asarray(item["point_2d"], dtype=np.float64).reshape(2)
        px = float(np.clip(pt[0], x0, x1))
        py = float(np.clip(pt[1], y0, y1))
    else:
        px, py = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return (x0, y0, x1, y1), (px, py)


def _norm_to_pixel_box(bbox_norm: tuple[float, float, float, float], w: int, h: int) -> tuple[int, int, int, int]:
    x0 = int(np.clip(np.floor(bbox_norm[0] * w / 1000.0), 0, w - 2))
    y0 = int(np.clip(np.floor(bbox_norm[1] * h / 1000.0), 0, h - 2))
    x1 = int(np.clip(np.ceil(bbox_norm[2] * w / 1000.0), x0 + 2, w))
    y1 = int(np.clip(np.ceil(bbox_norm[3] * h / 1000.0), y0 + 2, h))
    return x0, y0, x1, y1


def _segment_depth_surface(
    view: CameraView,
    bbox_norm: tuple[float, float, float, float],
    point_norm: tuple[float, float],
) -> tuple[np.ndarray, float]:
    """Segment the target surface inside bbox using local depth/plane separation + seed connectivity."""
    rgb = view.rgb
    depth = view.depth_m
    if depth is None:
        raise ValueError("RGB-D surface extraction requires metric depth")
    h, w = depth.shape
    x0, y0, x1, y1 = _norm_to_pixel_box(bbox_norm, w, h)
    px = int(np.clip(round(point_norm[0] * (w - 1) / 1000.0), x0, x1 - 1))
    py = int(np.clip(round(point_norm[1] * (h - 1) / 1000.0), y0, y1 - 1))

    # Estimate local background support plane z from a ring just outside the bbox
    pad = max(6, int(0.25 * max(x1 - x0, y1 - y0)))
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)
    ring_mask = np.zeros((h, w), dtype=bool)
    ring_mask[ry0:ry1, rx0:rx1] = True
    ring_mask[y0:y1, x0:x1] = False
    ring_pts = view.camera.unproject_depth(depth, ring_mask)
    support_z = float(np.quantile(ring_pts[:, 2], 0.35)) if len(ring_pts) >= 12 else 0.0

    # Extract seed depth & color in a small patch around point_norm
    sp = 2
    seed_patch_d = depth[max(y0, py - sp):min(y1, py + sp + 1), max(x0, px - sp):min(x1, px + sp + 1)]
    valid_seed = seed_patch_d[np.isfinite(seed_patch_d) & (seed_patch_d > 0.05)]
    if len(valid_seed) == 0:
        # Fall back to closest valid foreground depth inside box
        box_d = depth[y0:y1, x0:x1]
        valid_box = box_d[np.isfinite(box_d) & (box_d > 0.05)]
        if len(valid_box) == 0:
            raise ValueError("No valid depth pixels inside grounded bounding box")
        seed_d = float(np.quantile(valid_box, 0.25))
    else:
        seed_d = float(np.median(valid_seed))

    seed_rgb = rgb[max(y0, py - sp):min(y1, py + sp + 1), max(x0, px - sp):min(x1, px + sp + 1)].reshape(-1, 3).astype(np.float64)
    seed_color = np.median(seed_rgb, axis=0)

    # Region growing inside bbox (BFS on 4-connected neighbors with depth + color continuity)
    roi_h, roi_w = y1 - y0, x1 - x0
    roi_d = depth[y0:y1, x0:x1]
    roi_rgb = rgb[y0:y1, x0:x1].astype(np.float64)
    roi_valid = np.isfinite(roi_d) & (roi_d > 0.05) & (roi_d < 4.5)

    # First try depth-continuous flood fill from (py - y0, px - x0)
    sy, sx = py - y0, px - x0
    if not roi_valid[sy, sx]:
        ys, xs = np.nonzero(roi_valid)
        best = int(np.argmin((ys - sy) ** 2 + (xs - sx) ** 2))
        sy, sx = int(ys[best]), int(xs[best])
        seed_d = float(roi_d[sy, sx])

    visited = np.zeros((roi_h, roi_w), dtype=bool)
    queue = [(sy, sx)]
    visited[sy, sx] = True
    # Allow object depth extent up to ~20 cm from seed depth while preventing jumping across background steps
    max_step_depth = 0.018
    max_total_depth_diff = 0.16
    head = 0
    while head < len(queue):
        cy, cx = queue[head]
        head += 1
        cd = roi_d[cy, cx]
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < roi_h and 0 <= nx < roi_w and not visited[ny, nx] and roi_valid[ny, nx]:
                nd = roi_d[ny, nx]
                if abs(nd - cd) <= max_step_depth and abs(nd - seed_d) <= max_total_depth_diff:
                    color_dist = float(np.linalg.norm(roi_rgb[ny, nx] - roi_rgb[cy, cx]))
                    seed_color_dist = float(np.linalg.norm(roi_rgb[ny, nx] - seed_color))
                    # Accept smoothly continuous surfaces OR close depth with moderate color change
                    if abs(nd - cd) <= 0.006 or color_dist < 55.0 or seed_color_dist < 65.0:
                        visited[ny, nx] = True
                        queue.append((ny, nx))

    # If flood fill was too tiny (e.g. noisy boundary), relax to depth band within bbox
    if visited.sum() < 24:
        depth_band = roi_valid & (np.abs(roi_d - seed_d) <= 0.10)
        if depth_band.sum() >= 16:
            visited = depth_band
        else:
            visited = roi_valid

    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = visited
    return mask, support_z


def _filter_robot_points(points: np.ndarray, colors: np.ndarray, tcp_pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exclude points that belong to the robot's own fingers/wrist above the TCP."""
    if len(points) == 0:
        return points, colors
    rel = (points - tcp_pose[:3, 3]) @ tcp_pose[:3, :3]
    # Robot palm/wrist sits along negative TCP Z (z < -0.025) within 6 cm radial cylinder
    in_wrist = (rel[:, 2] < -0.025) & (rel[:, 2] > -0.22) & (np.linalg.norm(rel[:, :2], axis=1) < 0.075)
    keep = ~in_wrist
    if keep.sum() >= 16:
        return points[keep], colors[keep]
    return points, colors


def extract_grounded_surface(
    frame: SensorFrame,
    label: str,
    grounding_item: dict,
    *,
    fuse_wrist: bool = True,
) -> GroundedSurface:
    """Reconstruct a metric 3D target surface from VLM 2D grounding + calibrated RGB-D views."""
    bbox_norm, point_norm = parse_box_and_point(grounding_item)
    primary = frame.primary
    mask, support_z = _segment_depth_surface(primary, bbox_norm, point_norm)
    pts = primary.camera.unproject_depth(primary.depth_m, mask)
    v, u = np.nonzero(mask & np.isfinite(primary.depth_m) & (primary.depth_m > 0.02) & (primary.depth_m < 6.0))
    colors = primary.rgb[v, u].copy()

    pts, colors = _filter_robot_points(pts, colors, frame.tcp_pose)
    if len(pts) < 16:
        raise ValueError(f"Too few metric 3D points ({len(pts)}) for grounded target '{label}'")

    # Robust bounding box from primary view for fusing wrist-camera 3D points
    lo_p, hi_p = np.quantile(pts, [0.025, 0.975], axis=0)

    # Multi-view RGB-D fusion from ALL calibrated auxiliary cameras (wrist cams + front/side cams, zero leakage!)
    if fuse_wrist:
        margin = 0.008
        z_floor_cut = support_z + 0.007
        for vname, aux_view in frame.views.items():
            if vname == frame.primary_view or aux_view.depth_m is None:
                continue
            w_pts = aux_view.camera.unproject_depth(aux_view.depth_m)
            if len(w_pts) == 0:
                continue
            in_box = (
                np.all((w_pts >= lo_p - margin) & (w_pts <= hi_p + margin), axis=1)
                & (w_pts[:, 2] >= z_floor_cut)
            )
            if int(in_box.sum()) >= 16:
                valid_w = np.isfinite(aux_view.depth_m) & (aux_view.depth_m > 0.02) & (aux_view.depth_m < 6.0)
                wv, wu = np.nonzero(valid_w)
                w_colors = aux_view.rgb[wv, wu][in_box]
                w_pts_sel = w_pts[in_box]
                w_pts_sel, w_colors = _filter_robot_points(w_pts_sel, w_colors, frame.tcp_pose)
                if len(w_pts_sel) >= 16:
                    pts = np.concatenate((pts, w_pts_sel), axis=0)
                    colors = np.concatenate((colors, w_colors), axis=0)

    # Trim extreme statistical outliers
    med = np.median(pts, axis=0)
    dists = np.linalg.norm(pts - med, axis=1)
    cutoff = max(0.06, float(np.quantile(dists, 0.96)) * 1.35)
    keep = dists <= cutoff
    if keep.sum() >= 16:
        pts, colors = pts[keep], colors[keep]

    low, high = np.quantile(pts, [0.025, 0.975], axis=0)
    center = 0.5 * (low + high)
    norm_pts, normals = estimate_point_cloud_normals(pts, primary.camera.position_world, k=16, max_samples=512)
    mean_n = normals.mean(axis=0)
    n_len = float(np.linalg.norm(mean_n))
    dominant_normal = mean_n / n_len if n_len > 1e-8 else np.array([0.0, 0.0, 1.0])

    return GroundedSurface(
        label=label,
        bbox_norm=bbox_norm,
        point_norm=point_norm,
        mask_primary=mask,
        points_world=pts,
        colors_rgb=colors,
        normals_world=normals,
        normal_points_world=norm_pts,
        center=center,
        low=low,
        high=high,
        dominant_normal=dominant_normal,
        support_z=support_z,
    )


def extract_background_scene_points(
    frame: SensorFrame,
    focus_center: np.ndarray,
    radius_m: float = 0.35,
    max_points: int = 2400,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract local surrounding observed RGB-D points (for imagination context & collision check)."""
    view = frame.primary
    if view.depth_m is None:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.uint8)
    valid = np.isfinite(view.depth_m) & (view.depth_m > 0.05) & (view.depth_m < 3.5)
    pts = view.camera.unproject_depth(view.depth_m, valid)
    v, u = np.nonzero(valid)
    colors = view.rgb[v, u]
    pts, colors = _filter_robot_points(pts, colors, frame.tcp_pose)
    if len(pts) == 0:
        return pts, colors
    near = np.linalg.norm(pts - focus_center, axis=1) <= radius_m
    pts, colors = pts[near], colors[near]
    if len(pts) > max_points:
        rng = np.random.RandomState(0)
        idx = rng.choice(len(pts), max_points, replace=False)
        pts, colors = pts[idx], colors[idx]
    return pts, colors


@dataclass(frozen=True)
class ObjectProposal:
    """Class-agnostic RGB-D foreground tabletop object proposal (zero leakage)."""

    label: str
    bbox_px: tuple[int, int, int, int]  # (x0, y0, x1, y1) in primary image pixels
    bbox_norm: tuple[float, float, float, float]  # 0..1000 normalized
    point_norm: tuple[float, float]
    mask: np.ndarray  # (H, W) bool
    points_world: np.ndarray  # (N, 3)
    colors_rgb: np.ndarray  # (N, 3)
    center: np.ndarray  # (3,)
    support_z: float

    @property
    def span(self) -> np.ndarray:
        if len(self.points_world) < 4:
            return np.array([0.06, 0.06, 0.04], dtype=np.float64)
        lo = np.quantile(self.points_world, 0.05, axis=0)
        hi = np.quantile(self.points_world, 0.95, axis=0)
        return np.maximum(hi - lo, 0.002)

    @property
    def xy_span(self) -> float:
        sp = self.span
        return float(max(sp[0], sp[1]))


def extract_tabletop_proposals(
    frame: SensorFrame,
    *,
    max_proposals: int = 8,
    height_above_table_m: float = 0.008,
    robot_bases: list[tuple[float, float, float]] | None = None,
    exclude_tcp_sphere_m: float = 0.0,
    max_reach_m: float | None = None,
) -> list[ObjectProposal]:
    """Extract class-agnostic foreground object proposals purely from RGB-D depth + table plane.

    Benchmark-agnostic & camera-viewpoint-agnostic: masks robot arms, upper-arm links, pedestal
    columns, and (during placement) any held object near the TCP directly in 3D world coordinates
    using known robot kinematics, never relying on hardcoded image crops or simulator segmentation.
    """
    view = frame.primary
    if view.depth_m is None:
        return []
    depth = view.depth_m
    h, w = depth.shape
    valid = np.isfinite(depth) & (depth > 0.08) & (depth < 3.2)
    v_all, u_all = np.nonzero(valid)
    if len(u_all) < 200:
        return []

    # Unproject full valid image into world coordinates
    z_all = depth[v_all, u_all]
    fx, fy = view.camera.K[0, 0], view.camera.K[1, 1]
    cx, cy = view.camera.K[0, 2], view.camera.K[1, 2]
    x_cam = (u_all - cx) * z_all / fx
    y_cam = (v_all - cy) * z_all / fy
    pts_cam = np.column_stack((x_cam, y_cam, z_all))
    pts_w = pts_cam @ view.camera.T_world_camera[:3, :3].T + view.camera.T_world_camera[:3, 3]

    # Universal image ROI (works for ego overhead, third-person, and angled cameras alike)
    lower_roi = (v_all >= int(h * 0.03)) & (v_all <= int(h * 0.96)) & (u_all >= int(w * 0.03)) & (u_all <= int(w * 0.97))
    if lower_roi.sum() < 150:
        return []

    # Mask robot pedestal/base cylinders and wrist/arm links in 3D before estimating table plane
    is_robot = np.zeros(len(pts_w), dtype=bool)
    for arm_tcp in frame.arm_tcp_poses.values():
        rel_tcp = (pts_w - arm_tcp[:3, 3]) @ arm_tcp[:3, :3]
        is_robot |= (rel_tcp[:, 2] < 0.025) & (rel_tcp[:, 2] > -0.50) & (np.linalg.norm(rel_tcp[:, :2], axis=1) < 0.145)
        if exclude_tcp_sphere_m > 0.0:
            is_robot |= np.linalg.norm(pts_w - arm_tcp[:3, 3], axis=1) < float(exclude_tcp_sphere_m)
    for base_xyz in (robot_bases or []):
        b = np.asarray(base_xyz, dtype=np.float64)
        # Exclude robot mounting pedestal & shoulder column within 28 cm horizontal radius of base
        is_robot |= np.linalg.norm(pts_w[:, :2] - b[:2], axis=1) < 0.28

    table_cand = lower_roi & (~is_robot)
    if table_cand.sum() < 150:
        table_cand = lower_roi
    z_roi = pts_w[table_cand, 2]

    # Estimate dominant horizontal table plane z via fine histogram mode in lower 75% of z distribution
    z_lo, z_hi = float(np.quantile(z_roi, 0.05)), float(np.quantile(z_roi, 0.75))
    bins = max(12, int(round((z_hi - z_lo) / 0.006)))
    hist, edges = np.histogram(z_roi, bins=bins, range=(z_lo, max(z_hi, z_lo + 0.02)))
    peak = int(np.argmax(hist))
    table_z = 0.5 * (float(edges[peak]) + float(edges[peak + 1]))

    # Also mask elevated robot upper-arm / elbow links hovering high above the table (> table_z + 0.24 m)
    # near the robot base or along the kinematic line from robot base to TCP
    for base_xyz in (robot_bases or []):
        b = np.asarray(base_xyz, dtype=np.float64)
        dist_base_xy = np.linalg.norm(pts_w[:, :2] - b[:2], axis=1)
        is_robot |= (dist_base_xy < 0.46) & (pts_w[:, 2] > table_z + 0.23)
        for arm_tcp in frame.arm_tcp_poses.values():
            seg = arm_tcp[:3, 3] - np.array([b[0], b[1], table_z + 0.36])
            seg_len2 = float(np.dot(seg, seg))
            if seg_len2 > 1e-4:
                t_proj = np.clip(((pts_w - np.array([b[0], b[1], table_z + 0.36])) @ seg) / seg_len2, 0.0, 1.0)
                closest = np.array([b[0], b[1], table_z + 0.36]) + t_proj[:, None] * seg[None, :]
                is_robot |= (np.linalg.norm(pts_w - closest, axis=1) < 0.13) & (pts_w[:, 2] > table_z + 0.16)

    # Exclude high robot shoulder links (> 42 cm above table) while keeping bowls/bottles on cabinets & shelves
    is_high_arm = pts_w[:, 2] > (table_z + 0.42)
    # Foreground objects sit between table_z + threshold and table_z + 0.42
    fg_flags = lower_roi & (~is_robot) & (~is_high_arm) & (pts_w[:, 2] >= table_z + height_above_table_m)

    fg_mask = np.zeros((h, w), dtype=bool)
    fg_mask[v_all[fg_flags], u_all[fg_flags]] = True

    # Connected-component labeling (pure NumPy/Python BFS on downsampled or full grid) with depth-jump splitting
    # Downsample by 2 for fast, clean component discovery, then project back to full resolution
    ds = max(1, min(h, w) // 192)
    sm = fg_mask[::ds, ::ds]
    sd = depth[::ds, ::ds]
    sh, sw = sm.shape
    visited = np.zeros((sh, sw), dtype=bool)
    comps: list[list[tuple[int, int]]] = []
    min_pixels = max(14, int((h * w) / (ds * ds) * 0.0005))

    for y in range(sh):
        for x in range(sw):
            if not sm[y, x] or visited[y, x]:
                continue
            q = [(y, x)]
            visited[y, x] = True
            head = 0
            while head < len(q):
                cy_i, cx_i = q[head]
                head += 1
                cd = sd[cy_i, cx_i]
                for ny, nx in ((cy_i - 1, cx_i), (cy_i + 1, cx_i), (cy_i, cx_i - 1), (cy_i, cx_i + 1)):
                    if 0 <= ny < sh and 0 <= nx < sw and sm[ny, nx] and not visited[ny, nx]:
                        # Split touching objects when optical depth jumps by > 2.2 cm
                        if abs(float(sd[ny, nx] - cd)) <= 0.022:
                            visited[ny, nx] = True
                            q.append((ny, nx))
            if len(q) >= min_pixels:
                comps.append(q)

    if not comps:
        return []

    # Build proposals from connected components
    raw_props: list[tuple[float, ObjectProposal]] = []
    # Map full-res coords lookup
    z_grid = np.full((h, w), np.nan, dtype=np.float64)
    z_grid[v_all, u_all] = pts_w[:, 2]

    for comp in comps:
        ys = np.array([p[0] for p in comp]) * ds
        xs = np.array([p[1] for p in comp]) * ds
        x0, x1 = max(0, int(xs.min()) - ds), min(w, int(xs.max()) + ds + 1)
        y0, y1 = max(0, int(ys.min()) - ds), min(h, int(ys.max()) + ds + 1)
        # Skip huge full-frame background slabs (> 65% of image width AND height)
        if (x1 - x0) > int(0.65 * w) and (y1 - y0) > int(0.65 * h):
            continue
        comp_mask = np.zeros((h, w), dtype=bool)
        for py_s, px_s in comp:
            comp_mask[py_s * ds:min(h, (py_s + 1) * ds), px_s * ds:min(w, (px_s + 1) * ds)] = True
        comp_mask &= fg_mask
        if comp_mask.sum() < 24:
            continue
        c_pts = view.camera.unproject_depth(depth, comp_mask)
        cv, cu = np.nonzero(comp_mask & valid)
        c_cols = view.rgb[cv, cu].copy()
        if len(c_pts) < 20:
            continue
        lo, hi = np.quantile(c_pts, [0.03, 0.97], axis=0)
        # Metric 3D filter: skip huge room/furniture fixtures (> 45 cm wide) while keeping tall narrow bottles
        if float(max(hi[0] - lo[0], hi[1] - lo[1])) > 0.45:
            continue
        center = 0.5 * (lo + hi)
        # Exclude physically unreachable distant background furniture (e.g., back kitchen counters)
        if max_reach_m is not None and robot_bases:
            min_base_dist = min(
                float(np.linalg.norm(center - np.asarray(b, dtype=np.float64))) for b in robot_bases
            )
            if min_base_dist > float(max_reach_m) + 0.14:
                continue
        bbox_norm = (
            round(x0 * 1000.0 / w, 1),
            round(y0 * 1000.0 / h, 1),
            round(x1 * 1000.0 / w, 1),
            round(y1 * 1000.0 / h, 1),
        )
        point_norm = (0.5 * (bbox_norm[0] + bbox_norm[2]), 0.5 * (bbox_norm[1] + bbox_norm[3]))
        prop = ObjectProposal(
            label="",
            bbox_px=(x0, y0, x1, y1),
            bbox_norm=bbox_norm,
            point_norm=point_norm,
            mask=comp_mask,
            points_world=c_pts,
            colors_rgb=c_cols,
            center=center,
            support_z=table_z,
        )
        raw_props.append((float(len(c_pts)), prop))

    # Keep top-K largest tabletop objects, sorted left-to-right for intuitive visual scanning
    raw_props.sort(key=lambda t: -t[0])
    top = [p for _, p in raw_props[:max_proposals]]
    top.sort(key=lambda p: (p.bbox_px[0] + p.bbox_px[2]) * 0.5)
    labels = "ABCDEFGHJKLM"
    result: list[ObjectProposal] = []
    for i, p in enumerate(top):
        result.append(
            ObjectProposal(
                label=labels[i],
                bbox_px=p.bbox_px,
                bbox_norm=p.bbox_norm,
                point_norm=p.point_norm,
                mask=p.mask,
                points_world=p.points_world,
                colors_rgb=p.colors_rgb,
                center=p.center,
                support_z=p.support_z,
            )
        )
    return result


def _bbox_iou_px(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / (area_a + area_b - inter))


def proposal_from_grounding_item(
    frame: SensorFrame,
    grounding_item: dict,
    *,
    label: str = "",
) -> ObjectProposal | None:
    """Convert a VLM 2D bbox/point grounding item into an ObjectProposal strictly from RGB-D."""
    try:
        surf = extract_grounded_surface(frame, label="plan", grounding_item=grounding_item, fuse_wrist=False)
    except Exception:
        return None
    h, w = frame.primary.rgb.shape[:2]
    bbox_px = _norm_to_pixel_box(surf.bbox_norm, w, h)
    return ObjectProposal(
        label=label,
        bbox_px=bbox_px,
        bbox_norm=surf.bbox_norm,
        point_norm=surf.point_norm,
        mask=surf.mask_primary,
        points_world=surf.points_world,
        colors_rgb=surf.colors_rgb,
        center=surf.center,
        support_z=surf.support_z,
    )


def merge_plan_proposal(
    frame: SensorFrame,
    proposals: list[ObjectProposal],
    grounding_item: dict | None,
    *,
    iou_thresh: float = 0.35,
    area_ratio_thresh: float = 2.2,
    max_total: int = 9,
) -> list[ObjectProposal]:
    """Ensure the planner's tight 2D bbox is present as an explicit Grounding-by-Choice candidate.

    Tabletop connected-component segmentation merges stacked objects (e.g., a bowl sitting on a
    cabinet top, stove, or cookie box) into their support fixture or drops wide fixtures (>45 cm).
    Injecting the planner's own zero-leakage bbox whenever no existing proposal tightly matches it
    preserves crisp crop disambiguation without ever discarding elevated or stacked targets.
    """
    if not isinstance(grounding_item, dict) or "bbox_2d" not in grounding_item:
        return list(proposals)
    try:
        bbox_norm, _ = parse_box_and_point(grounding_item)
    except Exception:
        return list(proposals)
    h, w = frame.primary.rgb.shape[:2]
    plan_px = _norm_to_pixel_box(bbox_norm, w, h)
    plan_area = max(1, (plan_px[2] - plan_px[0]) * (plan_px[3] - plan_px[1]))
    # Ignore degenerate full-frame boxes
    if plan_area > int(0.65 * w * h):
        return list(proposals)

    for prop in proposals:
        iou = _bbox_iou_px(plan_px, prop.bbox_px)
        prop_area = max(1, (prop.bbox_px[2] - prop.bbox_px[0]) * (prop.bbox_px[3] - prop.bbox_px[1]))
        if iou >= iou_thresh and (prop_area / plan_area) <= area_ratio_thresh:
            return list(proposals)

    plan_prop = proposal_from_grounding_item(frame, grounding_item)
    if plan_prop is None:
        return list(proposals)
    # Anchor injected proposal's support_z to the scene table plane so objects sitting on
    # elevated cabinets/stoves display their true '+elev cm' height badge above the table!
    if proposals:
        table_z_ref = min(float(p.support_z) for p in proposals)
        if table_z_ref < plan_prop.support_z:
            plan_prop = ObjectProposal(
                label=plan_prop.label,
                bbox_px=plan_prop.bbox_px,
                bbox_norm=plan_prop.bbox_norm,
                point_norm=plan_prop.point_norm,
                mask=plan_prop.mask,
                points_world=plan_prop.points_world,
                colors_rgb=plan_prop.colors_rgb,
                center=plan_prop.center,
                support_z=table_z_ref,
            )

    merged = list(proposals)
    if len(merged) >= max_total:
        merged = merged[: max_total - 1]
    merged.append(plan_prop)
    merged.sort(key=lambda p: (p.bbox_px[0] + p.bbox_px[2]) * 0.5)
    labels = "ABCDEFGHJKLM"
    out: list[ObjectProposal] = []
    for i, p in enumerate(merged[: len(labels)]):
        out.append(
            ObjectProposal(
                label=labels[i],
                bbox_px=p.bbox_px,
                bbox_norm=p.bbox_norm,
                point_norm=p.point_norm,
                mask=p.mask,
                points_world=p.points_world,
                colors_rgb=p.colors_rgb,
                center=p.center,
                support_z=p.support_z,
            )
        )
    return out


def surface_from_proposal(frame: SensorFrame, prop: ObjectProposal, label: str, *, fuse_wrist: bool = True) -> GroundedSurface:
    """Convert a selected class-agnostic ObjectProposal directly into a GroundedSurface (fusing ALL RGB-D views)."""
    pts = prop.points_world.copy()
    colors = prop.colors_rgb.copy()
    # Strip support-plane floor halo pixels BEFORE fusion so flat boxes (e.g., butter/cream cheese)
    # retain their true metric width instead of being inflated by surrounding floor pixels!
    z_floor_cut = float(prop.support_z) + 0.006
    above_floor = pts[:, 2] >= z_floor_cut
    if int(above_floor.sum()) >= 20:
        pts = pts[above_floor]
        colors = colors[above_floor]
    lo_p, hi_p = np.quantile(pts, [0.025, 0.975], axis=0)
    if fuse_wrist:
        margin = 0.008
        for vname, aux_view in frame.views.items():
            if vname == frame.primary_view or aux_view.depth_m is None:
                continue
            w_pts = aux_view.camera.unproject_depth(aux_view.depth_m)
            if len(w_pts) == 0:
                continue
            in_box = (
                np.all((w_pts >= lo_p - margin) & (w_pts <= hi_p + margin), axis=1)
                & (w_pts[:, 2] >= float(prop.support_z) + 0.007)
            )
            if int(in_box.sum()) >= 16:
                valid_w = np.isfinite(aux_view.depth_m) & (aux_view.depth_m > 0.02) & (aux_view.depth_m < 6.0)
                wv, wu = np.nonzero(valid_w)
                w_cols = aux_view.rgb[wv, wu][in_box]
                w_sel, w_cols = _filter_robot_points(w_pts[in_box], w_cols, frame.tcp_pose)
                if len(w_sel) >= 16:
                    pts = np.concatenate((pts, w_sel), axis=0)
                    colors = np.concatenate((colors, w_cols), axis=0)
    low, high = np.quantile(pts, [0.025, 0.975], axis=0)
    center = 0.5 * (low + high)
    norm_pts, normals = estimate_point_cloud_normals(pts, frame.primary.camera.position_world, k=16, max_samples=512)
    mean_n = normals.mean(axis=0)
    n_len = float(np.linalg.norm(mean_n))
    dom_n = mean_n / n_len if n_len > 1e-8 else np.array([0.0, 0.0, 1.0])
    return GroundedSurface(
        label=label,
        bbox_norm=prop.bbox_norm,
        point_norm=prop.point_norm,
        mask_primary=prop.mask,
        points_world=pts,
        colors_rgb=colors,
        normals_world=normals,
        normal_points_world=norm_pts,
        center=center,
        low=low,
        high=high,
        dominant_normal=dom_n,
        support_z=prop.support_z,
    )


def snap_flat_landmark_surface(
    frame: SensorFrame,
    raw_surface: GroundedSurface,
    *,
    mode: str = "single",
    chroma_thresh: float = 26.0,
) -> GroundedSurface:
    """Refine a coarse 2D-clicked flat surface/empty-spot destination to <0.5 cm 3D accuracy.

    Strictly zero-leakage (purely calibrated RGB-D pixels):
      - `mode="single"`: segments flat/shallow color-contrasting surface patches (mats, trays, pads,
        coasters) on the tabletop plane and snaps `raw_surface` to the exact 3D geometric center
        (`0.5 * (q02 + q98)`) and real metric footprint of the nearest patch within 11 cm.
      - `mode="between_centroid"`: finds >=2 peer flat landmarks sharing the dominant landmark color
        around `raw_surface.center[:2]` (within 32 cm) and snaps `raw_surface.center[:2]` to their
        exact geometric 3D centroid (e.g. center of 4 mats or midpoint between 2 mats) when within 16 cm.
    """
    view = frame.primary
    if view.depth_m is None or view.rgb is None:
        return raw_surface
    depth = view.depth_m
    rgb = view.rgb
    h, w = depth.shape
    ds = max(1, min(h, w) // 192)
    sd = depth[::ds, ::ds]
    srgb = rgb[::ds, ::ds].astype(np.float32)
    sh, sw = sd.shape

    valid = np.isfinite(sd) & (sd > 0.08) & (sd < 3.2)
    vv, uu = np.nonzero(valid)
    if len(uu) < 120:
        return raw_surface

    u_full = uu * ds
    v_full = vv * ds
    z_all = sd[vv, uu]
    fx, fy = view.camera.K[0, 0], view.camera.K[1, 1]
    cx, cy = view.camera.K[0, 2], view.camera.K[1, 2]
    pts_cam = np.column_stack(((u_full - cx) * z_all / fx, (v_full - cy) * z_all / fy, z_all))
    pts_w = pts_cam @ view.camera.T_world_camera[:3, :3].T + view.camera.T_world_camera[:3, 3]

    # Mask out robot arms near TCPs so resting/moving grippers never create false flat landmarks
    is_robot = np.zeros(len(pts_w), dtype=bool)
    for arm_tcp in frame.arm_tcp_poses.values():
        is_robot |= np.linalg.norm(pts_w - arm_tcp[:3, 3], axis=1) < 0.14

    table_z = float(raw_surface.support_z)
    on_table = (~is_robot) & (np.abs(pts_w[:, 2] - table_z) <= 0.055)
    if int(on_table.sum()) < 80:
        return raw_surface

    cols_table = srgb[vv[on_table], uu[on_table]]
    bg_rgb = np.median(cols_table, axis=0)
    col_diff = np.linalg.norm(srgb[vv, uu] - bg_rgb[None, :], axis=1)
    fg_flags = on_table & (col_diff >= float(chroma_thresh))

    fg_mask = np.zeros((sh, sw), dtype=bool)
    fg_mask[vv[fg_flags], uu[fg_flags]] = True
    if int(fg_mask.sum()) < 12:
        return raw_surface

    # Map pixel -> world xyz on the downsampled grid
    world_grid = np.full((sh, sw, 3), np.nan, dtype=np.float64)
    world_grid[vv, uu] = pts_w

    visited = np.zeros((sh, sw), dtype=bool)
    patches: list[dict[str, np.ndarray]] = []
    min_px = max(10, int(sh * sw * 0.0004))

    for y in range(sh):
        for x in range(sw):
            if not fg_mask[y, x] or visited[y, x]:
                continue
            q = [(y, x)]
            visited[y, x] = True
            head = 0
            c0 = srgb[y, x]
            while head < len(q):
                cy_i, cx_i = q[head]
                head += 1
                for ny, nx in ((cy_i - 1, cx_i), (cy_i + 1, cx_i), (cy_i, cx_i - 1), (cy_i, cx_i + 1)):
                    if 0 <= ny < sh and 0 <= nx < sw and fg_mask[ny, nx] and not visited[ny, nx]:
                        # Keep pixels with consistent chroma inside the same flat landmark
                        if float(np.linalg.norm(srgb[ny, nx] - c0)) <= 65.0:
                            visited[ny, nx] = True
                            q.append((ny, nx))
            if len(q) < min_px:
                continue
            ys = np.array([p[0] for p in q], dtype=np.int32)
            xs = np.array([p[1] for p in q], dtype=np.int32)
            p_pts_raw = world_grid[ys, xs]
            fin_mask = np.isfinite(p_pts_raw[:, 0])
            p_pts = p_pts_raw[fin_mask]
            if len(p_pts) < min_px:
                continue
            p_cols = np.clip(srgb[ys, xs][fin_mask], 0, 255).astype(np.uint8)
            lo = np.quantile(p_pts, 0.02, axis=0)
            hi = np.quantile(p_pts, 0.98, axis=0)
            span_xy = hi[:2] - lo[:2]
            max_sp = float(max(span_xy[0], span_xy[1]))
            min_sp = float(min(span_xy[0], span_xy[1]))
            # Flat/shallow landmark physical size filter: 4.5 cm to 34 cm (mats, pads, shallow trays)
            if not (0.045 <= max_sp <= 0.34 and min_sp >= 0.032):
                continue
            # Exclude tall 3D objects (>5.5 cm height span) while keeping shallow trays/mats
            if float(hi[2] - lo[2]) > 0.055:
                continue
            center = 0.5 * (lo + hi)
            floor_z = float(np.quantile(p_pts[:, 2], 0.35))
            mean_col = np.mean(srgb[ys, xs], axis=0)
            patches.append({
                "center": center,
                "low": lo,
                "high": hi,
                "floor_z": np.array([floor_z], dtype=np.float64),
                "points": p_pts,
                "colors": p_cols,
                "color": mean_col,
                "max_span": np.array([max_sp], dtype=np.float64),
            })

    if not patches:
        return raw_surface

    ref_xy = raw_surface.center[:2]
    if mode == "single":
        best = min(patches, key=lambda p: float(np.linalg.norm(p["center"][:2] - ref_xy)))
        dist_m = float(np.linalg.norm(best["center"][:2] - ref_xy))
        if dist_m > 0.115:
            return raw_surface
        new_center = raw_surface.center.copy()
        new_center[:2] = best["center"][:2]
        new_low = np.minimum(raw_surface.low, best["low"])
        new_high = np.maximum(raw_surface.high, best["high"])
        # Use interior floor Z (q35) rather than raised tray rim Z so objects lower cleanly onto the tray/mat floor
        snap_z = float(best["floor_z"][0])
        new_high[2] = snap_z
        new_center[2] = snap_z
        return GroundedSurface(
            label=raw_surface.label,
            bbox_norm=raw_surface.bbox_norm,
            point_norm=raw_surface.point_norm,
            mask_primary=raw_surface.mask_primary,
            points_world=best["points"],
            colors_rgb=best["colors"],
            normals_world=raw_surface.normals_world,
            normal_points_world=raw_surface.normal_points_world,
            center=new_center,
            low=new_low,
            high=new_high,
            dominant_normal=raw_surface.dominant_normal,
            support_z=raw_surface.support_z,
        )

    if mode == "between_centroid":
        # Gather nearby flat landmarks within 32 cm of the coarse destination
        nearby = [p for p in patches if float(np.linalg.norm(p["center"][:2] - ref_xy)) <= 0.32]
        if len(nearby) < 2:
            return raw_surface
        # Group by dominant peer color (e.g. 2 or 4 identically colored mats around the empty center)
        best_group: list[dict[str, np.ndarray]] = []
        for p in nearby:
            grp = [q for q in nearby if float(np.linalg.norm(q["color"] - p["color"])) <= 48.0]
            if len(grp) > len(best_group):
                best_group = grp
        peers = best_group if len(best_group) >= 2 else nearby
        # If >4 peers exist, keep the 4 closest to ref_xy
        if len(peers) > 4:
            peers = sorted(peers, key=lambda p: float(np.linalg.norm(p["center"][:2] - ref_xy)))[:4]
        centroid_xy = np.mean([p["center"][:2] for p in peers], axis=0)
        if float(np.linalg.norm(centroid_xy - ref_xy)) > 0.16:
            return raw_surface
        new_center = raw_surface.center.copy()
        new_center[:2] = centroid_xy
        new_center[2] = table_z
        new_low = raw_surface.low.copy()
        new_high = raw_surface.high.copy()
        new_low[:2] = centroid_xy - 0.03
        new_high[:2] = centroid_xy + 0.03
        new_high[2] = table_z + 0.004
        return GroundedSurface(
            label=raw_surface.label,
            bbox_norm=raw_surface.bbox_norm,
            point_norm=raw_surface.point_norm,
            mask_primary=raw_surface.mask_primary,
            points_world=raw_surface.points_world,
            colors_rgb=raw_surface.colors_rgb,
            normals_world=raw_surface.normals_world,
            normal_points_world=raw_surface.normal_points_world,
            center=new_center,
            low=new_low,
            high=new_high,
            dominant_normal=raw_surface.dominant_normal,
            support_z=raw_surface.support_z,
        )

    return raw_surface
