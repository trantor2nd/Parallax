"""Multi-Orientation 6-DoF Affordance (Frozen AO-Grasp + Surface-Normal Geometry) & Feasibility Filter.

Fixes the key bottleneck found in legacy `InContext-GripperDirection`:
  - Legacy `affordance.py` hardcoded `z_axis = [0, 0, -1]` (pure top-down), making
    side-approach handles (e.g., cabinet drawers) and tall bottles unreachable or
    causing 74mm+ joint-limit tracking stalls.
  - Here we combine:
      1. Pretrained AO-Grasp PointNet++ point-level contact scoring (zero finetuning).
      2. Task-agnostic multi-orientation 6-DoF candidate synthesis driven solely by
         observed 3D point cloud extent & outward normals:
           * `pinch`: narrowest horizontal PCA axis (top-down / slightly tilted)
           * `rim`: automatically activated when horizontal span > 0.068 m (wide/hollow objects)
           * `side`: surface-normal approach for vertical faces/handles (tilted 35–75 deg)
           * `push`: planar contact behind the surface along push direction
      3. Kinematic Reachability & Observed-Cloud Collision Pre-Filter so VLM choices
         only contain physically executable poses.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .geometry import gripper_frame, make_pose, unit
from .perception import GroundedSurface
from .sensor_contract import WorkspaceLimits


# ---- Pure-NumPy AO-Grasp PointNet++ SSG/FP Inference (identical to published weights) ----

def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = a[:, None, :] - b[None, :, :]
    return np.einsum("ijk,ijk->ij", d, d)


def _fps(xyz: np.ndarray, count: int) -> np.ndarray:
    result = np.zeros(count, dtype=np.int64)
    best = np.full(len(xyz), 1e10, dtype=np.float32)
    for j in range(1, count):
        d = xyz - xyz[result[j - 1]]
        np.minimum(best, np.einsum("ij,ij->i", d, d), out=best)
        result[j] = int(best.argmax())
    return result


def _ball_query(xyz: np.ndarray, centers: np.ndarray, radius: float, count: int = 32) -> np.ndarray:
    indices = np.empty((len(centers), count), dtype=np.int64)
    r2 = radius * radius
    for start in range(0, len(centers), 64):
        nb = _sq_dists(centers[start:start + 64], xyz) < r2
        for i, mask in enumerate(nb, start):
            hits = np.flatnonzero(mask)[:count]
            if len(hits) == 0:
                nearest = int(np.argmin(_sq_dists(centers[i:i + 1], xyz)[0]))
                indices[i].fill(nearest)
            else:
                indices[i].fill(hits[0])
                indices[i, :len(hits)] = hits
    return indices


def _three_nn_interp(unknown: np.ndarray, known: np.ndarray, features: np.ndarray) -> np.ndarray:
    out = np.empty((len(unknown), features.shape[1]), dtype=np.float32)
    for start in range(0, len(unknown), 96):
        d2 = _sq_dists(unknown[start:start + 96], known)
        idx = np.argsort(d2, axis=1, kind="stable")[:, :3]
        dist = np.sqrt(np.maximum(np.take_along_axis(d2, idx, axis=1), 0.0))
        w = 1.0 / (dist + np.float32(1e-8))
        w /= w.sum(axis=1, keepdims=True)
        out[start:start + len(idx)] = (features[idx] * w[:, :, None]).sum(axis=1)
    return out


class _AOGraspPointNet:
    """Batch-1 NumPy inference for pretrained AO-Grasp PointNet++ point scores."""

    def __init__(self, weights: dict[str, np.ndarray]) -> None:
        self.w = weights
        self.blocks: dict[str, list[tuple[np.ndarray, np.ndarray, bool]]] = {}
        for idx in range(4):
            self._fold_block(f"pointnet2.SA_modules.{idx}.mlps.0")
            self._fold_block(f"pointnet2.FP_modules.{idx}.mlp")
        self._fold_block("pointnet2.fc_layer")

    def _fold_block(self, prefix: str) -> None:
        layers = []
        i = 0
        while f"{prefix}.{i}.conv.weight" in self.w:
            conv_w = self.w[f"{prefix}.{i}.conv.weight"].astype(np.float32)
            conv_w = conv_w.reshape(conv_w.shape[0], conv_w.shape[1])
            bias = self.w.get(f"{prefix}.{i}.conv.bias")
            bias = np.zeros(conv_w.shape[0], dtype=np.float32) if bias is None else bias.astype(np.float32)
            bn_w_key = f"{prefix}.{i}.bn.bn.weight"
            if bn_w_key in self.w:
                gamma = self.w[bn_w_key].astype(np.float32)
                beta = self.w[f"{prefix}.{i}.bn.bn.bias"].astype(np.float32)
                mean = self.w[f"{prefix}.{i}.bn.bn.running_mean"].astype(np.float32)
                var = self.w[f"{prefix}.{i}.bn.bn.running_var"].astype(np.float32)
                scale = gamma / np.sqrt(var + np.float32(1e-5))
                conv_w = conv_w * scale[:, None]
                bias = (bias - mean) * scale + beta
            has_relu = not (prefix == "pointnet2.fc_layer" and f"{prefix}.{i + 1}.conv.weight" not in self.w)
            layers.append((conv_w.T, bias, has_relu))
            i += 1
        self.blocks[prefix] = layers

    def _mlp(self, prefix: str, x: np.ndarray) -> np.ndarray:
        for w_t, b, relu in self.blocks[prefix]:
            x = x @ w_t + b
            if relu:
                np.maximum(x, 0.0, out=x)
        return x

    def __call__(self, xyz_cam: np.ndarray) -> np.ndarray:
        xyz_list = [xyz_cam.astype(np.float32)]
        feat_list = [None]
        sa_specs = [(512, 0.02, 32), (128, 0.04, 32), (32, 0.08, 32), (8, 0.16, 32)]
        for i, (npoint, radius, nsample) in enumerate(sa_specs):
            xyz = xyz_list[-1]
            feat = feat_list[-1]
            idx = _fps(xyz, npoint)
            new_xyz = xyz[idx]
            group = _ball_query(xyz, new_xyz, radius, nsample)
            grouped_xyz = xyz[group] - new_xyz[:, None, :]
            if feat is not None:
                x = np.concatenate((grouped_xyz, feat[group]), axis=-1)
            else:
                x = grouped_xyz
            out = self._mlp(f"pointnet2.SA_modules.{i}.mlps.0", x)
            xyz_list.append(new_xyz)
            feat_list.append(out.max(axis=1))
        feat = feat_list[-1]
        for i in range(4):
            src_idx = 4 - i
            dst_idx = 3 - i
            interp = _three_nn_interp(xyz_list[dst_idx], xyz_list[src_idx], feat)
            if feat_list[dst_idx] is not None:
                interp = np.concatenate((interp, feat_list[dst_idx]), axis=-1)
            feat = self._mlp(f"pointnet2.FP_modules.{i}.mlp", interp)
        logits = self._mlp("pointnet2.fc_layer", feat).reshape(-1)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


# ---- Multi-Orientation 6-DoF Proposals & Feasibility Filter ----

@dataclass(frozen=True)
class ContactProposal:
    pose: np.ndarray  # (4, 4) SE(3) target TCP pose (Z=approach, X=jaw closing)
    pre_pose: np.ndarray  # (4, 4) backed-off safe approach pose along -Z
    contact: np.ndarray  # (3,) world contact point on observed surface
    score: float  # Affordance + geometric quality score
    mode: str  # 'pinch', 'rim', 'side', 'push'
    feasible: bool = True
    reject_reason: str = ""


class FeasibilityFilter:
    """Kinematic workspace, ergonomic wrist angle, and observed-cloud collision filter."""

    def __init__(self, limits: WorkspaceLimits) -> None:
        self.limits = limits

    def check(
        self,
        pose: np.ndarray,
        *,
        scene_points: np.ndarray | None = None,
        target_points: np.ndarray | None = None,
        jaw_width_m: float = 0.06,
        support_z: float | None = None,
    ) -> tuple[bool, str]:
        p = pose[:3, 3]
        lo = np.asarray(self.limits.xyz_min, dtype=np.float64)
        hi = np.asarray(self.limits.xyz_max, dtype=np.float64)
        if np.any(p < lo) or np.any(p > hi):
            return False, "outside_workspace_box"

        base = np.asarray(self.limits.robot_base_xyz, dtype=np.float64)
        reach = float(np.linalg.norm(p - base))
        if reach > self.limits.max_reach_radius_m or reach < 0.18:
            return False, f"reach_radius_{reach:.2f}m"

        # Approach vector (+Z) must not point upward (Panda cannot approach from under table)
        z_axis = pose[:3, 2]
        if z_axis[2] > 0.25:
            return False, "upward_approach_unreachable"

        # Avoid backward wrist flip toward robot base (major cause of OSC singularity stalls!)
        to_target_xy = p[:2] - base[:2]
        n_xy = float(np.linalg.norm(to_target_xy))
        if n_xy > 0.05:
            radial_xy = to_target_xy / n_xy
            # Horizontal component of approach should generally point forward away from base or downward
            horiz_norm = float(np.linalg.norm(z_axis[:2]))
            if horiz_norm > 0.45 and float(np.dot(z_axis[:2] / horiz_norm, radial_xy)) < -0.55:
                return False, "wrist_backward_singularity"

        # Check palm/wrist collision against non-target scene points (e.g., cabinet wall / table)
        if scene_points is not None and len(scene_points) > 0:
            obs = scene_points
            if target_points is not None and len(target_points) > 0:
                # Exclude points within 1.5 cm of target surface bounding box
                t_lo = target_points.min(axis=0) - 0.015
                t_hi = target_points.max(axis=0) + 0.015
                in_target = np.all((obs >= t_lo) & (obs <= t_hi), axis=1)
                obs = obs[~in_target]
            if len(obs) > 0:
                rel = (obs - p) @ pose[:3, :3]
                # Palm volume: z in [-0.095, -0.032], |x| < 0.052, |y| < 0.024
                palm_hit = (
                    (rel[:, 2] >= -0.095)
                    & (rel[:, 2] <= -0.032)
                    & (np.abs(rel[:, 0]) <= 0.052)
                    & (np.abs(rel[:, 1]) <= 0.024)
                )
                if int(palm_hit.sum()) >= 6:
                    return False, f"palm_collision_{int(palm_hit.sum())}pts"
                # Finger tip clearance check against non-target obstacles (ignore flat table plane below support_z + 5mm
                # so valid low grasps on 2.5-3.5 cm boxes & flat plates are never falsely rejected!)
                half_w = 0.5 * jaw_width_m
                non_table = (
                    (obs[:, 2] > float(support_z) + 0.005)
                    if support_z is not None
                    else np.ones(len(obs), dtype=bool)
                )
                finger_hit = (
                    non_table
                    & (rel[:, 2] >= -0.032)
                    & (rel[:, 2] <= 0.008)
                    & (np.abs(rel[:, 1]) <= 0.010)
                    & ((np.abs(rel[:, 0] - half_w) <= 0.008) | (np.abs(rel[:, 0] + half_w) <= 0.008))
                )
                if int(finger_hit.sum()) >= 8:
                    return False, f"finger_collision_{int(finger_hit.sum())}pts"
        return True, ""


class MultiOrientationAffordance:
    """Frozen AO-Grasp scorer + task-agnostic multi-orientation 6-DoF contact proposer."""

    def __init__(self, weights_npz: str | Path | None = None) -> None:
        self._net: _AOGraspPointNet | None = None
        if weights_npz is not None and Path(weights_npz).is_file():
            with np.load(weights_npz, allow_pickle=False) as data:
                weights = {k: data[k] for k in data.files}
            self._net = _AOGraspPointNet(weights)

    @property
    def has_learned_scorer(self) -> bool:
        return self._net is not None

    def score_points(self, points_world: np.ndarray, camera_axes_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(points_world, dtype=np.float64)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) < 16:
            raise ValueError(f"Need >= 16 points for affordance scoring, got {len(pts)}")
        rng = np.random.RandomState(0)
        sample = rng.permutation(len(pts))[:2048]
        vis = pts[sample]
        if self._net is None:
            # Geometric fallback when AO-Grasp weights are ablated (`--no-affordance`)
            lo, hi = np.quantile(vis, [0.05, 0.95], axis=0)
            z_norm = (vis[:, 2] - lo[2]) / max(hi[2] - lo[2], 1e-4)
            scores = np.clip(0.3 + 0.5 * z_norm, 0.05, 0.95)
            return vis, scores
        rel_cam = (vis - vis.mean(axis=0)) @ camera_axes_world
        order = np.arange(len(vis))
        if len(order) < 1024:
            order = np.concatenate((order, rng.choice(order, 1024 - len(order), replace=True)))
        scores = self._net(rel_cam[order].astype(np.float32))[:len(vis)]
        return vis, scores.astype(np.float64)

    def propose(
        self,
        surface: GroundedSurface,
        tcp_pose: np.ndarray,
        camera_axes_world: np.ndarray,
        limits: WorkspaceLimits,
        *,
        interaction_op: str = "grasp",
        scene_points: np.ndarray | None = None,
        failed_contacts: list[np.ndarray] | None = None,
        max_proposals: int = 6,
    ) -> list[ContactProposal]:
        """Generate diverse, feasible 6-DoF proposals from observed surface + AO-Grasp."""
        vis_pts, scores = self.score_points(surface.points_world, camera_axes_world)
        filt = FeasibilityFilter(limits)
        failed = failed_contacts or []
        order = np.argsort(-scores, kind="stable")

        span = surface.span
        xy_max = float(max(span[0], span[1]))
        height = float(span[2])
        # Pre-compute horizontal PCA extent strictly on elevated object points (ignoring table floor halo)
        # using robust quantiles (q95 - q05) so 4.8 cm solid boxes (butter/cream cheese/pudding) are NEVER
        # inflated by floor pixels and misclassified as wide hollow bowls!
        elev_mask = vis_pts[:, 2] >= (float(surface.support_z) + 0.008)
        pca_pts = vis_pts[elev_mask] if int(elev_mask.sum()) >= 16 else vis_pts
        xy_centered = pca_pts[:, :2] - np.median(pca_pts[:, :2], axis=0)
        eigvals, eigvecs = np.linalg.eigh(np.cov(xy_centered.T))
        narrow_axis = np.array([eigvecs[0, 0], eigvecs[1, 0], 0.0])
        wide_axis = np.array([eigvecs[0, 1], eigvecs[1, 1], 0.0])
        p_narrow = xy_centered @ eigvecs[:, 0]
        p_wide = xy_centered @ eigvecs[:, 1]
        narrow_span = float(np.quantile(p_narrow, 0.96) - np.quantile(p_narrow, 0.04))
        wide_span = float(np.quantile(p_wide, 0.96) - np.quantile(p_wide, 0.04))
        # Detect wide/hollow containers even when a single RGB-D camera observes only a front half-moon crescent:
        # a solid rectangular box (e.g. butter 10.5x4.8cm) has top points covering its centroid (q05 ~ 0.04*wide),
        # whereas a hollow ring or 180-deg bowl crescent has an empty center (q05 >= 0.18*wide).
        lip_z_check = float(surface.high[2]) - min(0.015, 0.28 * max(height, 0.01))
        top_pts_xy = vis_pts[vis_pts[:, 2] >= lip_z_check, :2]
        if len(top_pts_xy) >= 8 and wide_span > 1e-4:
            rad_top = np.linalg.norm(top_pts_xy - surface.center[:2], axis=1)
            hollow_center = float(np.quantile(rad_top, 0.05)) > (0.16 * wide_span)
        else:
            hollow_center = False
        is_hollow_crescent = (wide_span > limits.max_jaw_width_m * 1.05) and hollow_center
        is_wide = (narrow_span > limits.max_jaw_width_m * 0.80) or is_hollow_crescent
        can_pinch = not is_wide
        # Detect predominantly vertical face (e.g., cabinet drawer front / vertical handle)
        dom_n = surface.dominant_normal
        is_vertical_face = abs(float(dom_n[2])) < 0.55

        raw: list[ContactProposal] = []

        def _too_close_to_failed(pt: np.ndarray) -> bool:
            return any(float(np.linalg.norm(pt - fc)) < 0.018 for fc in failed)

        def _add(pose: np.ndarray, contact: np.ndarray, score: float, mode: str, backoff: float = 0.085) -> None:
            # Keep yaw consistent with current TCP X to avoid unnecessary 180-deg wrist spin
            R = pose[:3, :3].copy()
            if float(np.dot(R[:, 0], tcp_pose[:3, 0])) < 0.0:
                R[:, 0] = -R[:, 0]
                R[:, 1] = -R[:, 1]
            pose_clean = make_pose(R, pose[:3, 3])
            pre_pos = pose_clean[:3, 3] - pose_clean[:3, 2] * backoff
            pre_pose = make_pose(R, pre_pos)
            ok, reason = filt.check(
                pose_clean,
                scene_points=scene_points,
                target_points=surface.points_world,
                support_z=float(surface.support_z),
            )
            if ok:
                pre_ok, pre_reason = filt.check(pre_pose, scene_points=None)
                if not pre_ok:
                    ok, reason = False, f"pre_{pre_reason}"
            if not ok:
                return
            # Deduplicate spatially & angularly
            for existing in raw:
                if (
                    float(np.linalg.norm(pose_clean[:3, 3] - existing.pose[:3, 3])) < 0.012
                    and abs(float(np.dot(pose_clean[:3, 2], existing.pose[:3, 2]))) > 0.94
                    and abs(float(np.dot(pose_clean[:3, 0], existing.pose[:3, 0]))) > 0.92
                ):
                    return
            raw.append(ContactProposal(pose_clean, pre_pose, contact.copy(), float(score), mode, True, ""))

        # 1. Surface-Normal / Side-Angled Grasp (primary for pull handles & tall slender objects; secondary for tabletop)
        is_tall_slender = (
            interaction_op == "grasp"
            and height >= 0.135
            and narrow_span <= min(0.085, limits.max_jaw_width_m * 0.94)
            and (height / max(xy_max, 0.02)) >= 1.6
        )
        if is_tall_slender:
            # Direct radial waist side-grasp from robot base toward object center:
            # avoids overhead wrist joint limits and cap collisions on tall upright bottles/cans.
            base_xy = np.asarray(limits.robot_base_xyz[:2], dtype=np.float64)
            rad_xy = surface.center[:2] - base_xy
            rn = float(np.linalg.norm(rad_xy))
            if rn > 1e-4:
                rad_dir = rad_xy / rn
                for tilt, z_frac, bonus in ((-0.22, 0.48, 0.28), (-0.35, 0.56, 0.22)):
                    app_z = unit(np.array([rad_dir[0], rad_dir[1], tilt], dtype=np.float64))
                    horiz_close = np.cross(app_z, np.array([0.0, 0.0, 1.0]))
                    if np.linalg.norm(horiz_close) < 1e-4:
                        continue
                    R = gripper_frame(app_z, horiz_close)
                    waist_z = max(float(surface.support_z) + 0.045, float(surface.support_z) + z_frac * height)
                    pos = np.array([surface.center[0], surface.center[1], waist_z], dtype=np.float64)
                    if not _too_close_to_failed(pos):
                        _add(make_pose(R, pos), pos, float(scores.max()) + bonus, "side", backoff=0.065)

        if interaction_op in ("grasp", "pull", "rotate") and (is_vertical_face or height > 0.09 or interaction_op == "pull"):
            # Sample highest-scoring points on the normal cloud
            n_pts = surface.normal_points_world
            n_vecs = surface.normals_world
            # Map AO-Grasp scores to nearest normal_points
            d2 = _sq_dists(n_pts, vis_pts)
            n_scores = scores[np.argmin(d2, axis=1)]
            n_order = np.argsort(-n_scores, kind="stable")
            # Prioritize side approach for pull handles & tall slender bottles; for compact objects let pinch / rim rank first!
            prefer_side = (interaction_op == "pull") or is_tall_slender
            side_cap = 3 if prefer_side else 2
            down_tilt = -0.06 if interaction_op == "pull" else (-0.22 if is_tall_slender else -0.48)
            # For pull handles, compute a clean horizontal outward face normal so upward normals on the
            # top edge of a cylindrical bar NEVER tilt a horizontal pull into an impossible top-down approach!
            pull_out_xy: np.ndarray | None = None
            if interaction_op == "pull":
                vert_n = n_vecs[np.abs(n_vecs[:, 2]) < 0.65]
                base_xy = np.asarray(limits.robot_base_xyz[:2], dtype=np.float64)
                to_base_xy = base_xy - surface.center[:2]
                ref_dir = (to_base_xy / max(float(np.linalg.norm(to_base_xy)), 1e-6)) if float(np.linalg.norm(to_base_xy)) > 0.05 else np.array([0.0, 1.0])
                if len(vert_n) >= 3:
                    h_vecs = vert_n[:, :2].copy()
                    h_vecs[(h_vecs @ ref_dir) < 0.0] *= -1.0
                    mh = np.mean(h_vecs, axis=0)
                    if float(np.linalg.norm(mh)) > 0.20:
                        pull_out_xy = mh / float(np.linalg.norm(mh))
                if pull_out_xy is None:
                    dn_xy = surface.dominant_normal[:2]
                    if float(np.linalg.norm(dn_xy)) > 0.20:
                        d_u = dn_xy / float(np.linalg.norm(dn_xy))
                        pull_out_xy = d_u if float(np.dot(d_u, ref_dir)) >= 0.0 else -d_u
                    else:
                        pull_out_xy = ref_dir
            for idx in n_order[:40]:
                pt = n_pts[idx]
                if _too_close_to_failed(pt):
                    continue
                outward = n_vecs[idx]
                if interaction_op == "pull" and pull_out_xy is not None:
                    # Strictly horizontal approach perpendicular to cabinet face with gentle downward clearance,
                    # and strictly vertical jaw closing so fingers straddle ABOVE & BELOW the horizontal bar!
                    approach_z = unit(np.array([-pull_out_xy[0], -pull_out_xy[1], -0.10], dtype=np.float64))
                    vert_hint = np.array([0.0, 0.0, 1.0])
                    closing_options = [(vert_hint, 0.22)]
                else:
                    # Blend outward normal downward so wrist clears tabletop clutter
                    approach_z = unit(-outward + np.array([0.0, 0.0, down_tilt]))
                    # For horizontal handles/bars, vertical closing axis straddles above & below the bar cleanly
                    vert_hint = np.array([0.0, 0.0, 1.0])
                    horiz_hint = np.cross(approach_z, vert_hint)
                    # Prefer vertical closing on horizontal-handle surfaces; include horizontal for tall bottles/knobs
                    closing_options = (
                        [(vert_hint, 0.14), (horiz_hint, 0.0)]
                        if (span[0] > span[2] * 1.1 or span[1] > span[2] * 1.1)
                        else [(horiz_hint, 0.08 if prefer_side else 0.0), (vert_hint, 0.0)]
                    )
                for closing_hint, orient_bonus in closing_options:
                    if np.linalg.norm(closing_hint) < 1e-4:
                        continue
                    R = gripper_frame(approach_z, closing_hint)
                    # Keep pull pre-contact clear of cabinet wood face (final axial seat applies +10 mm onto handle)
                    pen_m = 0.008 if interaction_op == "pull" else 0.022
                    pos = pt + approach_z * pen_m
                    side_bonus = ((0.08 if is_vertical_face else 0.0) + orient_bonus) if prefer_side else -0.06
                    _add(
                        make_pose(R, pos),
                        pt,
                        float(n_scores[idx]) + side_bonus,
                        "side",
                        backoff=0.075 if interaction_op == "pull" else 0.055,
                    )
                if len([r for r in raw if r.mode == "side"]) >= side_cap:
                    break

        # 2. Rim-Wall Grasp (automatically generated for wide/hollow containers like bowls & pots)
        if interaction_op in ("grasp", "place") and is_wide:
            radial = vis_pts[:, :2] - surface.center[:2]
            rad_norm = np.linalg.norm(radial, axis=1)
            lip_z = surface.high[2] - min(0.010, 0.18 * height)
            r_thresh = 0.58 * float(np.quantile(rad_norm, 0.95))
            rim_mask = (vis_pts[:, 2] >= lip_z) & (rad_norm >= r_thresh)
            rim_indices = np.flatnonzero(rim_mask)
            rim_indices = rim_indices[np.argsort(-scores[rim_indices], kind="stable")]
            for i in rim_indices[:40]:
                pt = vis_pts[i]
                if _too_close_to_failed(pt):
                    continue
                r_vec = radial[i]
                rn = float(np.linalg.norm(r_vec))
                if rn < 1e-5:
                    continue
                x_rad = np.array([r_vec[0] / rn, r_vec[1] / rn, 0.0])
                x_tan = np.array([-r_vec[1] / rn, r_vec[0] / rn, 0.0])
                # Dip firmly onto the wall/rim (thin flat plates/pans < 4 cm need low z = support_z + 5 mm!)
                min_rim_z = float(surface.support_z) + (0.005 if height < 0.040 else 0.014)
                pos = pt.copy()
                pos[2] = max(min_rim_z, min(float(pt[2]), float(surface.high[2])) - min(0.028, 0.55 * height))
                # Radial closing straddles circular bowl/plate rims; tangential/perpendicular closing
                # straddles protruding handles ONLY on genuinely elongated handled objects (aspect > 1.35,
                # e.g., frying pans/mugs), NEVER on symmetric circular plates/bowls!
                R_rad = gripper_frame(np.array([0.0, 0.0, -1.0]), x_rad)
                is_elongated_handle = (
                    (wide_span / max(narrow_span, 0.02)) > 1.35
                    and rn > 0.78 * float(np.quantile(rad_norm, 0.95))
                )
                _add(make_pose(R_rad, pos), pt, float(scores[i]) + (0.14 if is_elongated_handle else 0.18), "rim", backoff=0.065)
                if is_elongated_handle:
                    R_tan = gripper_frame(np.array([0.0, 0.0, -1.0]), x_tan)
                    _add(make_pose(R_tan, pos), pt, float(scores[i]) + 0.25, "rim", backoff=0.065)
                if len([r for r in raw if r.mode == "rim"]) >= 4:
                    break

        # 3. Top-Down Center Pinch (cleanest collision-free grasp for tabletop cans, boxes, bottles, knobs)
        if interaction_op in ("grasp", "rotate"):
            if can_pinch and narrow_span <= limits.max_jaw_width_m * 0.98:
                # Adapt vertical grasp depth to object height:
                # - Low flat boxes (< 4.5 cm): descend close to support plane
                # - Tall narrow bottles (> 14 cm): descend past the tapered neck/cap onto the solid bottle body
                if height < 0.045:
                    z_grasp = max(float(surface.support_z) + 0.008, float(surface.high[2]) - 0.65 * height)
                elif height > 0.14:
                    z_grasp = max(float(surface.support_z) + 0.035, float(surface.high[2]) - min(0.072, 0.44 * height))
                else:
                    z_grasp = max(float(surface.support_z) + 0.015, float(surface.high[2]) - min(0.034, 0.45 * height))
                pinch_ergo = 0.20 if interaction_op == "grasp" else 0.08
                for closing, bonus in ((narrow_axis, pinch_ergo), (wide_axis, pinch_ergo - 0.06)):
                    axis_span = float(np.ptp(xy_centered @ closing[:2]))
                    if axis_span > limits.max_jaw_width_m * 0.96:
                        continue
                    R = gripper_frame(np.array([0.0, 0.0, -1.0]), closing)
                    pos = np.array([surface.center[0], surface.center[1], z_grasp])
                    if not _too_close_to_failed(pos):
                        _add(make_pose(R, pos), pos, float(scores.max()) + bonus, "pinch", backoff=0.065)
                # Also propose around highest AO-Grasp scored points
                for i in order[:20]:
                    pt = vis_pts[i]
                    if _too_close_to_failed(pt):
                        continue
                    R = gripper_frame(np.array([0.0, 0.0, -1.0]), narrow_axis)
                    proj = (vis_pts[:, :2] - pt[:2]) @ narrow_axis[:2]
                    l_q, r_q = np.quantile(proj, [0.05, 0.95])
                    z_pt = (
                        max(float(surface.support_z) + 0.008, float(surface.high[2]) - 0.65 * height)
                        if height < 0.045
                        else (
                            z_grasp
                            if height > 0.14
                            else max(float(surface.support_z) + 0.016, min(float(pt[2]) - 0.012, float(surface.high[2]) - 0.015))
                        )
                    )
                    pos = np.array([
                        pt[0] + 0.5 * (l_q + r_q) * narrow_axis[0],
                        pt[1] + 0.5 * (l_q + r_q) * narrow_axis[1],
                        z_pt,
                    ])
                    _add(make_pose(R, pos), pt, float(scores[i]) + (0.12 if interaction_op == "grasp" else 0.0), "pinch", backoff=0.065)
                    if len([r for r in raw if r.mode == "pinch"]) >= 3:
                        break

        # 4. Push contact (closed-finger side approach behind object)
        if interaction_op == "push":
            for angle_deg in (0.0, 45.0, -45.0, 90.0, -90.0):
                ang = np.deg2rad(angle_deg)
                dir_xy = np.array([np.cos(ang), np.sin(ang), 0.0])
                R = gripper_frame(np.array([0.0, 0.0, -1.0]), dir_xy)
                offset = max(0.05, 0.55 * xy_max)
                pos = np.array([
                    surface.center[0] - dir_xy[0] * offset,
                    surface.center[1] - dir_xy[1] * offset,
                    float(surface.center[2]),
                ])
                _add(make_pose(R, pos), surface.center, 0.6, "push", backoff=0.07)

        raw.sort(key=lambda c: -c.score)
        return raw[:max_proposals]
