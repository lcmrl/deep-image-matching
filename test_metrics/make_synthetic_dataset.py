"""Build a synthetic dataset from a real one, for metrics_evaluation.py (SYNTHETIC=True).

From the source dataset (default: Cyprus) it takes
  - the ground-truth camera poses (results/<source>/ground_truth/gt_poses.txt),
  - the focal length, image size and sparse point cloud of the GT reconstruction,
and writes (no images):
  Datasets/<target>/cameras.yaml   perfect pinhole (SIMPLE_PINHOLE, principal point at
                                   the image centre, no distortion)
  Datasets/<target>/gt.txt         ~N_POINTS check points equally distributed inside the
                                   ellipsoid fitted (RANSAC) to the GT sparse cloud; if the
                                   ellipsoid is almost flat, inside its 2D ellipse
  Datasets/<target>/markers.xml    exact projections of the gt.txt points in every GT
                                   camera (in front of the camera and inside the image),
                                   Metashape markers format
  results/<target>/ground_truth/gt_poses.txt   copy of the source GT poses

Run:  python test_metrics/make_synthetic_dataset.py [Cyprus|Romania]   (default Cyprus)
"""

import shutil
import sys
from pathlib import Path
from xml.dom import minidom
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCES = {"Cyprus": "Cyprus_synthetic", "Romania": "Romania_synthetic"}  # source -> target
SOURCE = sys.argv[1] if len(sys.argv) > 1 else "Cyprus"
TARGET = SOURCES[SOURCE]

# Check points: ellipsoid fitted to the GT sparse cloud (moved to the gt_poses.txt frame)
N_POINTS = 100  # (approximate) number of check points
SPARSE_MIN_TRACK = 3  # sparse points used for the fit: track length >= this
SPARSE_MAX_REPROJ_PX = 2.0  # ... and reprojection error <= this
RANSAC_ITERS = 500  # random minimal samples
RANSAC_SAMPLE = 10  # points per sample (>= 4 for a 3D covariance)
RANSAC_INLIER_CHI2 = 7.81  # chi2(3 dof, 95%): Mahalanobis^2 threshold for inliers
ELLIPSOID_COVERAGE = 0.95  # ellipsoid size: contains this fraction of the inliers
FLAT_RATIO = 0.15  # smallest / middle semi-axis below this -> 2D ellipse
MIN_VIEWS = 3  # check points projecting in fewer GT cameras are dropped
SEED = 0


def read_points(path: Path) -> dict:
    pts = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        v = [c.strip() for c in line.split(",")] if "," in line else line.split()
        pts[v[0]] = np.array(v[1:4], dtype=np.float64)
    return pts


def read_poses(path: Path) -> dict:
    """gt_poses.txt -> {image_name: (R cam_from_world, C)}."""
    from scipy.spatial.transform import Rotation

    poses = {}
    for line in open(path):
        if not line.strip() or line.startswith("#"):
            continue
        v = line.strip().split(",")
        C = np.array(v[1:4], dtype=np.float64)
        qw, qx, qy, qz = map(float, v[4:8])
        poses[v[0]] = (Rotation.from_quat([qx, qy, qz, qw]).as_matrix(), C)
    return poses


def source_camera():
    """Focal (mean of fx, fy), width, height and the source GT reconstruction."""
    import pycolmap

    rec_dirs = sorted((ROOT / "results" / SOURCE / "ground_truth").glob("*/reconstruction/*"))
    rec = max(
        (pycolmap.Reconstruction(d) for d in rec_dirs), key=lambda r: r.num_reg_images()
    )
    cam = next(iter(rec.cameras.values()))
    p = np.asarray(cam.params, dtype=np.float64)
    if cam.model.name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        f = p[0]
    else:
        f = (p[0] + p[1]) / 2
    return float(f), int(cam.width), int(cam.height), rec


def umeyama(src: np.ndarray, dst: np.ndarray):
    """Similarity dst ~ s * R @ src + t (least squares)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    A, B = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(B.T @ A / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / A.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def gt_sparse_cloud(rec, poses: dict) -> np.ndarray:
    """GT sparse points (filtered) in the gt_poses.txt frame. The COLMAP -> GT
    similarity is estimated from the camera centres (same images)."""
    src, dst = [], []
    for im in rec.images.values():
        if im.name in poses and im.has_pose:
            src.append(np.asarray(im.projection_center()))
            dst.append(poses[im.name][1])
    s, R, t = umeyama(np.array(src), np.array(dst))
    res = np.linalg.norm((s * (R @ np.array(src).T)).T + t - np.array(dst), axis=1)
    print(f"COLMAP -> GT frame: scale {s:.4f}, camera centre residual RMS "
          f"{np.sqrt(np.mean(res**2)):.4f} m ({len(src)} cameras)")
    P = np.array([
        p.xyz for p in rec.points3D.values()
        if p.track.length() >= SPARSE_MIN_TRACK and p.error <= SPARSE_MAX_REPROJ_PX
    ])
    return (s * (R @ P.T)).T + t


def ransac_ellipsoid(P: np.ndarray, rng):
    """Robust ellipsoid of a point cloud.

    RANSAC: random samples of RANSAC_SAMPLE points give a hypothesis (mean, covariance);
    the covariance is rescaled so that the median Mahalanobis^2 of all points equals
    the chi2(3) median (fair comparison between hypotheses) and the hypothesis with
    most inliers (Mahalanobis^2 <= RANSAC_INLIER_CHI2) wins. The ellipsoid is then
    refined on the inliers (a few iterations). Returns centre, axes (columns, sorted
    by decreasing size), semi-axes, inlier mask.
    """
    chi2_median = 2.366  # chi2(3 dof) median

    def maha2(mu, cov):
        d = P - mu
        return np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d)

    best, best_n = None, -1
    for _ in range(RANSAC_ITERS):
        S = P[rng.choice(len(P), RANSAC_SAMPLE, replace=False)]
        mu, cov = S.mean(0), np.cov(S.T)
        if np.linalg.cond(cov) > 1e8:
            continue
        d2 = maha2(mu, cov)
        d2 *= chi2_median / np.median(d2)
        n = int((d2 <= RANSAC_INLIER_CHI2).sum())
        if n > best_n:
            best, best_n = d2 <= RANSAC_INLIER_CHI2, n
    inl = best
    for _ in range(10):  # refinement on the inliers
        mu, cov = P[inl].mean(0), np.cov(P[inl].T)
        d2 = maha2(mu, cov)
        d2 *= chi2_median / np.median(d2[inl])
        new = d2 <= RANSAC_INLIER_CHI2
        if np.array_equal(new, inl):
            break
        inl = new
    mu, cov = P[inl].mean(0), np.cov(P[inl].T)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    # size: the ellipsoid contains ELLIPSOID_COVERAGE of the inliers
    k = np.sqrt(np.quantile(maha2(mu, cov)[inl], ELLIPSOID_COVERAGE))
    return mu, evecs, k * np.sqrt(evals), inl


def plot_checkpoints(cloud, inl, centre, axes, semi, grid, cam_centres, out_file):
    """Check points, ellipse(s), sparse cloud and cameras in the ellipsoid axes frame:
    plane of axes 1-2 (left) and 1-3 (right)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    to_local = lambda X: (X - centre) @ axes
    L, G, Cc = to_local(cloud), to_local(grid), to_local(cam_centres)
    sub = np.random.default_rng(0).choice(len(L), min(len(L), 20000), replace=False)
    t = np.linspace(0, 2 * np.pi, 200)
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (i, j) in zip(axs, [(0, 1), (0, 2)]):
        ax.scatter(L[sub][inl[sub], i], L[sub][inl[sub], j], s=1, c="#b0b0b0",
                   label="sparse cloud (RANSAC inliers)", rasterized=True)
        ax.scatter(L[sub][~inl[sub], i], L[sub][~inl[sub], j], s=1, c="#f4a3a3",
                   label="sparse cloud (outliers)", rasterized=True)
        ax.plot(semi[i] * np.cos(t), semi[j] * np.sin(t), c="#191919", lw=1.5,
                label="fitted ellipsoid")
        ax.scatter(Cc[:, i], Cc[:, j], s=14, marker="^", c="#191919", label="GT cameras")
        ax.scatter(G[:, i], G[:, j], s=28, c="#257de0", edgecolors="white", lw=0.8,
                   label="synthetic check points", zorder=5)
        ax.set_xlabel(f"ellipsoid axis {i + 1} [m]")
        ax.set_ylabel(f"ellipsoid axis {j + 1} [m]")
        # view: ellipsoid + cameras (+15%), far outliers are clipped
        ref = np.vstack([Cc[:, [i, j]], [[-semi[i], -semi[j]], [semi[i], semi[j]]]])
        lo, hi = ref.min(0), ref.max(0)
        pad = 0.15 * (hi - lo).max()
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
        ax.set_aspect("equal", adjustable="box")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axs[0].legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3, frameon=False,
                  fontsize=9, markerscale=2)
    fig.suptitle(f"{TARGET}: {len(grid)} check points, semi-axes "
                 f"{np.round(semi, 2)} m", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150, facecolor="white")
    plt.close(fig)


def grid_in_unit_ball(n: int, dim: int) -> np.ndarray:
    """Regular grid (spacing chosen by bisection) inside the unit ball/disk of `dim`
    dimensions, with about n points. Mapped by an affine transform, the points stay
    equally distributed inside an ellipsoid/ellipse."""
    def grid(spacing):
        m = int(np.floor(1 / spacing))
        ax = np.arange(-m, m + 1) * spacing
        g = np.stack(np.meshgrid(*[ax] * dim, indexing="ij"), -1).reshape(-1, dim)
        return g[np.linalg.norm(g, axis=1) <= 1 + 1e-9]

    lo, hi = 1e-3, 2.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if len(grid(mid)) > n:
            lo = mid
        else:
            hi = mid
    cands = [grid(lo), grid(hi)]
    return min(cands, key=lambda g: abs(len(g) - n))


def main():
    src_ds, dst_ds = ROOT / "Datasets" / SOURCE, ROOT / "Datasets" / TARGET
    src_gt, dst_gt = ROOT / "results" / SOURCE / "ground_truth", ROOT / "results" / TARGET / "ground_truth"
    dst_ds.mkdir(parents=True, exist_ok=True)
    dst_gt.mkdir(parents=True, exist_ok=True)

    # Camera: perfect pinhole with the source focal length
    f, w, h, rec = source_camera()
    cx, cy = w / 2, h / 2
    (dst_ds / "cameras.yaml").write_text(
        f"# Synthetic dataset generated by make_synthetic_dataset.py from {SOURCE}\n"
        "# Perfect pinhole: SIMPLE_PINHOLE [f, cx, cy], principal point at the image\n"
        "# centre, no distortion. width/height are used by metrics_evaluation.py\n"
        "# (SYNTHETIC=True), since there are no images.\n\n"
        "general:\n"
        '  camera_model: "simple-pinhole" # ["simple-pinhole", "pinhole", "simple-radial", "opencv"]\n'
        '  openmvg_camera_model: "pinhole" # ["pinhole", "pinhole_radial_k3", "pinhole_brown_t2"]\n'
        "  single_camera: True\n"
        "  intrinsics: ~  # None\n\n"
        "cam0:\n"
        '  camera_model: "simple-pinhole"\n'
        f"  intrinsics: [{f:.6f}, {cx:.1f}, {cy:.1f}]\n"
        f"  width: {w}\n"
        f"  height: {h}\n"
        '  images: "*"\n'
    )

    # GT poses: plain copy
    shutil.copy(src_gt / "gt_poses.txt", dst_gt / "gt_poses.txt")
    poses = read_poses(dst_gt / "gt_poses.txt")

    # Check points: equally distributed inside the RANSAC ellipsoid of the sparse cloud
    rng = np.random.default_rng(SEED)
    cloud = gt_sparse_cloud(rec, poses)
    centre, axes, semi, inl = ransac_ellipsoid(cloud, rng)
    flat = semi[2] / semi[1] < FLAT_RATIO
    dim = 2 if flat else 3
    print(f"sparse cloud: {len(cloud)} points, RANSAC inliers {inl.sum()} "
          f"({100 * inl.mean():.1f}%)")
    print(f"ellipsoid: centre {np.round(centre, 3)}, semi-axes {np.round(semi, 3)} m, "
          f"smallest/middle {semi[2] / semi[1]:.3f} -> "
          f"{'2D ellipse (flat)' if flat else '3D ellipsoid'}")

    def visible(X):
        """(camera index, u, v) of the exact projections of X in the GT cameras."""
        out = []
        for ci, name in enumerate(names):
            R, C = poses[name]
            x, y, z = R @ (X - C)
            if z <= 0:
                continue
            u, v = f * x / z + cx, f * y / z + cy
            if 0 <= u < w and 0 <= v < h:
                out.append((ci, u, v))
        return out

    names = sorted(poses)
    unit = grid_in_unit_ball(N_POINTS, dim)
    grid = centre + (unit * semi[:dim]) @ axes[:, :dim].T
    obs = [visible(X) for X in grid]
    keep = [i for i, o in enumerate(obs) if len(o) >= MIN_VIEWS]
    print(f"check points: {len(grid)} sampled, {len(grid) - len(keep)} dropped "
          f"(seen by < {MIN_VIEWS} cameras) -> {len(keep)}")
    grid = grid[keep]
    labels = [str(i + 1) for i in range(len(grid))]
    proj = {(lab, ci): (u, v) for lab, k_ in zip(labels, keep) for ci, u, v in obs[k_]}
    with open(dst_ds / "gt.txt", "w") as fo:
        for lab, X in zip(labels, grid):
            fo.write(f"{lab},{X[0]:.6f},{X[1]:.6f},{X[2]:.6f}\n")
    plot_checkpoints(cloud, inl, centre, axes, semi, grid,
                     np.array([poses[n][1] for n in names]),
                     dst_gt / "synthetic_checkpoints.png")
    np.savetxt(dst_gt / "sparse_cloud_gt_frame.txt",
               np.column_stack([cloud, inl.astype(int)]), fmt="%.4f %.4f %.4f %d",
               header="X Y Z ransac_inlier (GT sparse cloud in the gt_poses.txt frame)")

    # markers.xml (Metashape layout, as read by read_metashape_markers)
    doc = ET.Element("document", version="2.0.0")
    chunk = ET.SubElement(doc, "chunk", label=f"{TARGET} (synthetic)", enabled="true")
    sensors = ET.SubElement(chunk, "sensors", next_id="1")
    sensor = ET.SubElement(sensors, "sensor", id="0", label="synthetic pinhole", type="frame")
    ET.SubElement(sensor, "resolution", width=str(w), height=str(h))
    cams = ET.SubElement(chunk, "cameras", next_id=str(len(names)))
    for ci, name in enumerate(names):
        ET.SubElement(cams, "camera", id=str(ci), sensor_id="0", label=Path(name).stem)
    mks = ET.SubElement(chunk, "markers", next_id=str(len(labels)))
    for mi, lab in enumerate(labels):
        ET.SubElement(mks, "marker", id=str(mi), label=lab)
    frame = ET.SubElement(ET.SubElement(chunk, "frames", next_id="1"), "frame", id="0")
    fmk = ET.SubElement(frame, "markers")
    for mi, lab in enumerate(labels):
        m = ET.SubElement(fmk, "marker", marker_id=str(mi))
        for ci in range(len(names)):
            if (lab, ci) in proj:
                u, v = proj[(lab, ci)]
                ET.SubElement(m, "location", camera_id=str(ci), pinned="true",
                              x=f"{u:.5f}", y=f"{v:.5f}")
    xml = minidom.parseString(ET.tostring(doc)).toprettyxml(indent="  ", encoding="UTF-8")
    (dst_ds / "markers.xml").write_bytes(xml)

    # Report
    per_point = np.array([sum((lab, ci) in proj for ci in range(len(names))) for lab in labels])
    per_cam = np.array([sum((lab, ci) in proj for lab in labels) for ci in range(len(names))])
    print(f"camera: SIMPLE_PINHOLE f={f:.3f} cx={cx} cy={cy} ({w}x{h})")
    print(f"projections: {len(proj)} | cameras per point min/median/max "
          f"{per_point.min()}/{int(np.median(per_point))}/{per_point.max()} | "
          f"points per camera min/median/max {per_cam.min()}/{int(np.median(per_cam))}/{per_cam.max()}")
    print(f"written: {dst_ds}/{{cameras.yaml,gt.txt,markers.xml}}, {dst_gt}/gt_poses.txt")


if __name__ == "__main__":
    main()
