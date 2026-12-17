"""
Extract and match local features with deep-image-matching (used as a Python module)
on the test datasets used for metrics evaluation.

Currently configured for:
    dataset:  ./test_metrics/Datasets/Cyprus
    pipeline: superpoint+lightglue

Steps:
    1. DIM feature extraction + matching, export to COLMAP, pycolmap reconstruction
    2. Triangulation of the check points in <dataset>/markers.xml (Metashape format)
       with the camera poses and intrinsics of the reconstruction
    3. 7-parameter similarity (rotation, translation, scale) between the triangulated
       points and <dataset>/gt.txt (optionally robust, with RANSAC), and RMSE of the check points after the transformation
    4. The similarity is applied to the COLMAP poses, which are saved as ground-truth
       poses in results/<dataset>/ground_truth/gt_poses.txt
    5. Evaluation (results/<dataset>/evaluation): N_TRIPLETS covisible image triplets
       that see >= 3 check points are sampled; for each triplet DIM matching +
       reconstruction is run, the check points are triangulated, the similarity to
       gt.txt is estimated and the RMSE after the transformation is reported.
       The relative poses of each triplet are also compared with the GT poses with the
       IMC 2023 metric (rotation / translation errors and mAA)
"""

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

import deep_image_matching as dim
from deep_image_matching import logger, timer

# Paths are resolved relative to this file, so the script can be launched from anywhere
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "Datasets" / "Romania_synthetic" # "Cyprus" "Romania" "Cyprus_synthetic" "Romania_synthetic"
IMAGE_DIR = DATASET_DIR / "images_full_selection"

# Synthetic dataset (no images, built by make_synthetic_dataset.py):
#   Datasets/<name>/cameras.yaml  perfect pinhole (cam0: intrinsics [f, cx, cy], width,
#                                 height)
#   Datasets/<name>/gt.txt        synthetic check points
#   Datasets/<name>/markers.xml   their exact projections in the GT cameras
#   results/<name>/ground_truth/gt_poses.txt   GT poses (copied from the real dataset)
# With SYNTHETIC=True no matching is run: the "reconstruction" of each triplet is a COLMAP
# model with the GT poses (+ optional noise) expressed in a random similarity frame
# (random scale, rotation, translation, like an arbitrary SfM frame). The check points
# are triangulated from markers.xml (+ optional pixel noise) and evaluated as usual.
# The GT reconstruction step is skipped and the sparse3D metrics are not available.
SYNTHETIC = True
SYNTHETIC_PIXEL_NOISE_PX = 0.0  # std of the Gaussian noise added to the projections
# Pose noise on each image of a synthetic triplet: [min, max] range. For every image and
# every component a magnitude is drawn uniformly in [min, max] and a random sign (+/-)
# is assigned. [0, 0] = no noise on that component.
#   omega / phi / kappa: rotations about the camera x / y / z (optical) axis [deg]
#   X / Y / Z: camera centre shift along the GT (world) axes [m]
SYNTHETIC_OMEGA_NOISE_DEG = [0.01, 0.5]
SYNTHETIC_PHI_NOISE_DEG = [0.01, 0.5]
SYNTHETIC_KAPPA_NOISE_DEG = [0.01, 0.5]
SYNTHETIC_X_NOISE_M = [0.01, 0.1]
SYNTHETIC_Y_NOISE_M = [0.01, 0.1]
SYNTHETIC_Z_NOISE_M = [0.01, 0.1]
SYNTHETIC_SEED = 0

PIPELINE = "superpoint+lightglue"
STRATEGY = "bruteforce"
QUALITY = "low"
TILING = "none"

# Ground truth: reconstruction used to estimate the reference poses + gt_poses.txt
GT_DIR = ROOT / "results" / DATASET_DIR.name / "ground_truth"
OUTPUT_DIR = GT_DIR / f"{PIPELINE}_{STRATEGY}_{QUALITY}"
GT_POSES_FILE = GT_DIR / "gt_poses.txt"

# True:  rerun extraction, matching and reconstruction (OUTPUT_DIR is overwritten), then
#        re-estimate the ground-truth poses
# False: reuse the existing ground truth. If GT_POSES_FILE is missing but the
#        reconstruction exists, the poses are computed from it (no re-matching)
RUN_GT_RECONSTRUCTION = False

# Robust (RANSAC) estimation of the similarity between triangulated points and gt.txt.
# A check point is an outlier if its 3D residual after alignment is > RANSAC_THRESHOLD
# (ground-truth units, e.g. metres). Outliers are excluded from the final fit and RMSE.
ROBUST_ALIGNMENT = True
RANSAC_THRESHOLD = 0.03

# Evaluation on image triplets
EVAL_DIR = ROOT / "results" / DATASET_DIR.name / "evaluation"
EVAL_PIPELINE = PIPELINE
EVAL_STRATEGY = "bruteforce"
EVAL_QUALITY = QUALITY
EVAL_TILING = TILING
N_TRIPLETS = 30  # number of triplets sampled for the evaluation
TRIPLET_SEED = 0
# A triplet is valid if >= MIN_TRIPLET_COVISIBLE points of the GT sparse reconstruction
# are seen by all three images, and >= MIN_TRIPLET_CHECKPOINTS check points are observed
# in >= MIN_CHECKPOINT_VIEWS images of the triplet
MIN_TRIPLET_COVISIBLE = 100
MIN_TRIPLET_CHECKPOINTS = 3
MIN_CHECKPOINT_VIEWS = 2
# Check points observations: manual projections from markers.xml; in images without a
# manual projection, the GT check points are reprojected with the GT poses/intrinsics
# (only points that are inside the image by at least this margin, in pixels)
REPROJECTION_MARGIN = 20
# True:  rerun DIM matching + reconstruction for each triplet
# False: reuse the triplet reconstructions already in EVAL_DIR (metrics recomputed)
RUN_EVAL_RECONSTRUCTION = True
# A triplet is flagged as 'degenerate' (e.g. diverged self-calibration) if the mean
# reprojection error of its triangulated check points exceeds this value (pixels)
MAX_CHECKPOINT_REPROJ_PX = 5.0
# Metrics to compute (and show in the summary / ranking plot). Available codes:
#   "checkpoint_rmse"  RMSE 3D on the real check points (markers.xml + gt.txt)
#   "checkpoint_median" median 3D error on the real check points
#   "sparse3d_median"  median 3D residual on the GT sparse points (sparse3D)
#   "sparse3d_rmse"    RMSE 3D on the GT sparse points (sparse3D)
#   "sparse3d_mAA"     mAA of the sparse3D residuals (thresholds from GSD)
#   "pose_mAA"         IMC 2023 mAA, rotation + translation
#   "pose_mAA_q"       IMC 2023 mAA, rotation only
#   "pose_mAA_t"       IMC 2023 mAA, translation only
#   "horn_mAA"         IMC 2024/25 camera-centre mAA (Horn registration, imc_notebooks/metric_horn.py)
# Without "checkpoint_rmse"/"checkpoint_median", triplets are selected by covisibility only.
METRICS = [
    "checkpoint_rmse",
    "checkpoint_median",
    #"sparse3d_median",
    #"sparse3d_rmse",
    #"sparse3d_mAA",
    "pose_mAA",
    "pose_mAA_q",
    "pose_mAA_t",
    "horn_mAA",
]
ALL_METRICS = (
    "checkpoint_rmse", "checkpoint_median", "sparse3d_median", "sparse3d_rmse",
    "sparse3d_mAA", "pose_mAA", "pose_mAA_q", "pose_mAA_t", "horn_mAA",
)


SPARSE3D_METRICS = ("sparse3d_median", "sparse3d_rmse", "sparse3d_mAA")
CHECKPOINT_METRICS = ("checkpoint_rmse", "checkpoint_median")


def _use(*codes) -> bool:
    """True if at least one of the metric codes is selected in METRICS.

    The sparse3D metrics need the GT sparse reconstruction: never used with SYNTHETIC.
    """
    unknown = set(METRICS) - set(ALL_METRICS)
    if unknown:
        raise ValueError(f"Unknown metric code(s) in METRICS: {sorted(unknown)}")
    active = [m_ for m_ in METRICS if not (SYNTHETIC and m_ in SPARSE3D_METRICS)]
    return any(c in active for c in codes)
# sparse3D metric: GT sparse points (tie points) used as synthetic check points.
# Kept if seen by >= SPARSE3D_MIN_TRACK cameras of the GT reconstruction (projection
# inside the image) and mean reprojection error in the GT reconstruction
# <= SPARSE3D_MAX_REPROJ_PX; used in a triplet if observed by >= MIN_CHECKPOINT_VIEWS
# of its images.
SPARSE3D_MIN_TRACK = 3  # min number of GT cameras seeing a synthetic check point
SPARSE3D_MAX_REPROJ_PX = 1.0
# IMC 2023 pose metric: thresholds are paired (th_q[i], th_t[i]) as in compute_mAA.
# Translation thresholds are in GT units (metres, from gt_poses.txt).
ROT_THRESHOLDS_DEG = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
# IMC 2024/2025 camera-centre metric (imc_notebooks/metric_horn.py), per triplet: the
# predicted camera centres are registered to the GT ones with Horn's similarity in a
# RANSAC over camera triplets (one best model per threshold); for each threshold th_i
#   acc_i = max(0, #cameras with centre error < th_i - HORN_TO_DEC) / (3 - HORN_TO_DEC)
# and horn_mAA is the mean of acc_i over the thresholds (the first HORN_SKIP_THRESHOLDS
# skipped). IMC uses to_dec=3 on whole scenes; with 3 cameras per triplet that gives
# 0/0, so HORN_TO_DEC must be < 3 here (0 = every camera counts).
# With only 3 cameras the similarity (7 dof) leaves 2 dof of residual: the metric
# measures how much the triangle of camera centres is deformed (camera rotations are
# not used).
HORN_THRESHOLDS_M = [0.02, 0.05, 0.10, 0.20, 0.50, 1.00, 2.00]
HORN_SKIP_THRESHOLDS = 0  # IMC default: 2
HORN_TO_DEC = 0  # IMC default: 3 (not usable on triplets)
HORN_INL_CF = 0  # IMC default
HORN_STRICT_CF = -1  # IMC default
TRANS_THRESHOLDS_M = [0.02, 0.05, 0.10, 0.20, 0.50, 1.00, 2.00]
# sparse3D mAA: mean, over SPARSE3D_N_THRESHOLDS log-spaced thresholds in
# [GSD / SPARSE3D_TH_BETTER, GSD * SPARSE3D_TH_WORSE], of the fraction of sparse3D
# points with 3D residual below the threshold (residuals after the least-squares
# similarity used for sparse3D RMSE)
GSD = 0.01  # ground sampling distance [m]
SPARSE3D_N_THRESHOLDS = 10
SPARSE3D_TH_BETTER = 5  # smallest threshold = GSD / SPARSE3D_TH_BETTER
SPARSE3D_TH_WORSE = 1000  # largest threshold = GSD * SPARSE3D_TH_WORSE


def sparse3d_thresholds() -> np.ndarray:
    return np.logspace(
        np.log10(GSD / SPARSE3D_TH_BETTER),
        np.log10(GSD * SPARSE3D_TH_WORSE),
        SPARSE3D_N_THRESHOLDS,
    )


def sparse3d_mAA(dist: np.ndarray) -> tuple:
    """(mAA, accuracy per threshold) of the 3D residuals dist."""
    acc = np.array([(np.asarray(dist) < th).mean() for th in sparse3d_thresholds()])
    return float(acc.mean()), acc


def extract_features(
    image_dir: Path = IMAGE_DIR,
    output_dir: Path = OUTPUT_DIR,
    pipeline: str = PIPELINE,
    strategy: str = STRATEGY,
    quality: str = QUALITY,
    tiling: str = TILING,
    camera_options: Path = None,
    skip_reconstruction: bool = False,
):
    """Run DIM extraction + matching and return paths to features.h5 and matches.h5.

    Camera settings are read from `camera_options`; if not given, a `cameras.yaml`
    is expected in the dataset folder (the parent of `image_dir`).
    """
    timer.start()

    if camera_options is None:
        camera_options = Path(image_dir).parent / "cameras.yaml"
    camera_options = Path(camera_options)
    if not camera_options.is_file():
        raise FileNotFoundError(
            f"Camera options file not found: {camera_options}. "
            "Each dataset folder must contain a cameras.yaml."
        )

    args = {
        "images": str(image_dir),
        "outs": str(output_dir),
        "pipeline": pipeline,
        "strategy": strategy,
        "quality": quality,
        "tiling": tiling,
        "force": True,
        "skip_reconstruction": skip_reconstruction,
        "graph": False,
        "verbose": False,
        "camera_options": str(camera_options),
    }
    config = dim.Config(args)

    matcher = dim.ImageMatcher(config)
    feature_path, match_path = matcher.run()
    timer.update("Feature extraction and matching")
    logger.info(f"Features: {feature_path}")
    logger.info(f"Matches:  {match_path}")
    logger.info(f"Cameras:  {camera_options}")

    # Export to COLMAP database (always needed for the reconstruction)
    database_path = config.general["output_dir"] / "database.db"
    if database_path.exists():
        database_path.unlink()
    dim.io.export_to_colmap(
        img_dir=config.general["image_dir"],
        feature_path=feature_path,
        match_path=match_path,
        database_path=database_path,
        camera_config_path=config.general["camera_options"],
    )
    timer.update("Export to COLMAP")
    logger.info(f"COLMAP database: {database_path}")

    # Incremental reconstruction with pycolmap.
    # NOTE: 'skip_reconstruction' in the config is only a flag; ImageMatcher does not
    # run the reconstruction itself, so it must be called explicitly here.
    if not config.general["skip_reconstruction"]:
        if dim.NO_PYCOLMAP:
            logger.error("pycolmap is not installed: skipping reconstruction.")
        else:
            dim.reconstruction.incremental_reconstruction(
                database_path=database_path,
                image_dir=config.general["image_dir"],
                sfm_dir=config.general["output_dir"] / "reconstruction",
                reconstruction_options={},
                refine_intrinsics=True,
                ignore_two_view_tracks=True,
                filter_min_tri_angle=None,
                export_ply=True,
                export_text=True,
                export_bundler=False,
            )
            timer.update("Reconstruction")

    timer.print("Total execution time")
    return feature_path, match_path


# ---------------------------------------------------------------------------
# Check-point triangulation
# ---------------------------------------------------------------------------


def read_metashape_markers(markers_xml: Path) -> dict:
    """Parse a Metashape markers XML export.

    Returns:
        {marker_label: {image_stem: (x, y)}} with image coordinates in pixels
        (origin at the top-left corner of the image, same convention as COLMAP).
    """
    root = ET.parse(markers_xml).getroot()
    chunk = root.find("chunk")

    camera_labels = {
        cam.get("id"): cam.get("label") for cam in chunk.iter("camera")
    }
    # Marker definitions (id -> label) are the <marker> elements with an 'id' attribute
    marker_labels = {
        m.get("id"): m.get("label")
        for m in chunk.find("markers").findall("marker")
    }

    markers = {}
    for frame in chunk.find("frames").findall("frame"):
        for m in frame.find("markers").findall("marker"):
            label = marker_labels.get(m.get("marker_id"), m.get("marker_id"))
            for loc in m.findall("location"):
                cam_label = camera_labels.get(loc.get("camera_id"))
                if cam_label is None:
                    continue
                markers.setdefault(label, {})[cam_label] = (
                    float(loc.get("x")),
                    float(loc.get("y")),
                )
    return markers


def _opencv_intrinsics(camera):
    """Map a COLMAP camera to OpenCV (K, dist, is_fisheye).

    Returns None for models without an OpenCV equivalent.
    """
    m = camera.model.name
    p = np.asarray(camera.params, dtype=np.float64)
    if m in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        f, cx, cy = p[:3]
        fx = fy = f
    elif m in ("PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE"):
        fx, fy, cx, cy = p[:4]
    else:
        return None
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    if m in ("SIMPLE_PINHOLE", "PINHOLE"):
        dist = np.zeros(4)
    elif m == "SIMPLE_RADIAL":
        dist = np.array([p[3], 0, 0, 0])
    elif m == "RADIAL":
        dist = np.array([p[3], p[4], 0, 0])
    elif m == "OPENCV":  # k1, k2, p1, p2
        dist = p[4:8]
    elif m == "FULL_OPENCV":  # k1, k2, p1, p2, k3, k4, k5, k6
        dist = p[4:12]
    else:  # OPENCV_FISHEYE: k1, k2, k3, k4
        dist = p[4:8]
    return K, dist, m == "OPENCV_FISHEYE"


def undistort_to_normalized(camera, pts: np.ndarray) -> np.ndarray:
    """Pixel coordinates -> undistorted normalized coordinates (x/z, y/z)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    cv_cam = _opencv_intrinsics(camera)
    if cv_cam is None:
        # No OpenCV equivalent (e.g. THIN_PRISM_FISHEYE): let COLMAP invert the model
        logger.warning(
            f"Camera model {camera.model.name} not supported by OpenCV, "
            "using pycolmap to undistort."
        )
        out = np.asarray(camera.cam_from_img(pts.reshape(-1, 2)), dtype=np.float64)
        return out[:, :2] / out[:, 2:3] if out.shape[1] == 3 else out

    K, dist, fisheye = cv_cam
    if fisheye:
        und = cv2.fisheye.undistortPoints(pts, K, dist)
    else:
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
        und = cv2.undistortPointsIter(pts, K, dist, None, None, criteria)
    return und.reshape(-1, 2)


def project_points(camera, R: np.ndarray, t: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Project world points with the full camera model (pixels)."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, 1, 3)
    cv_cam = _opencv_intrinsics(camera)
    if cv_cam is None:
        Xc = (R @ X.reshape(-1, 3).T + t.reshape(3, 1)).T
        return np.asarray(camera.img_from_cam(Xc), dtype=np.float64)[:, :2]
    K, dist, fisheye = cv_cam
    rvec, _ = cv2.Rodrigues(R)
    if fisheye:
        uv, _ = cv2.fisheye.projectPoints(X, rvec, t.reshape(3, 1), K, dist)
    else:
        uv, _ = cv2.projectPoints(X, rvec, t.reshape(3, 1), K, dist)
    return uv.reshape(-1, 2)


def triangulate_nview(P_list, pts_norm) -> np.ndarray:
    """Triangulate one point from >= 2 views (normalized coordinates).

    Two views: cv2.triangulatePoints. More views: linear N-view DLT
    (cv2.triangulatePoints only supports two views).
    """
    if len(P_list) == 2:
        Xh = cv2.triangulatePoints(
            P_list[0],
            P_list[1],
            pts_norm[0].reshape(2, 1),
            pts_norm[1].reshape(2, 1),
        )
        Xh = Xh.ravel()
    else:
        A = []
        for P, (x, y) in zip(P_list, pts_norm):
            A.append(x * P[2] - P[0])
            A.append(y * P[2] - P[1])
        _, _, Vt = np.linalg.svd(np.asarray(A))
        Xh = Vt[-1]
    return Xh[:3] / Xh[3]


def _largest_model_dir(reconstruction_dir: Path) -> Path:
    """reconstruction/ may contain several models (0, 1, ...): pick the largest."""
    import pycolmap

    def is_model(d: Path) -> bool:  # binary or text COLMAP model
        return (d / "images.bin").exists() or (d / "images.txt").exists()

    reconstruction_dir = Path(reconstruction_dir)
    if is_model(reconstruction_dir):
        return reconstruction_dir
    candidates = [d for d in reconstruction_dir.iterdir() if d.is_dir() and is_model(d)]
    if not candidates:
        raise FileNotFoundError(f"No COLMAP model found in {reconstruction_dir}")
    return max(candidates, key=lambda d: pycolmap.Reconstruction(d).num_reg_images())


def triangulate_markers(
    markers_xml: Path,
    reconstruction_dir: Path,
    out_file: Path,
    min_views: int = 2,
    observations: dict = None,
    kind: str = "markers",
) -> dict:
    """Triangulate the check points of markers_xml with the reconstruction's
    camera poses and intrinsics, and save them to out_file.

    If observations ({label: {image_stem: (x, y)}}) is given, it is used instead of
    markers_xml.

    Output format (one point per line, comma separated, like gt.txt):
        label,X,Y,Z,n_views,mean_reproj_err_px,max_reproj_err_px
    Coordinates are in the reconstruction reference system.
    """
    import pycolmap

    model_dir = _largest_model_dir(reconstruction_dir)
    rec = pycolmap.Reconstruction(model_dir)
    logger.info(f"Triangulating {kind} with model {model_dir}")

    # Image stem -> (camera, R, t, P = [R|t]) for registered images
    views = {}
    for image in rec.images.values():
        if hasattr(image, "has_pose") and not image.has_pose:
            continue
        pose = image.cam_from_world
        pose = pose() if callable(pose) else pose
        Rt = np.asarray(pose.matrix(), dtype=np.float64)
        views[Path(image.name).stem] = (
            rec.cameras[image.camera_id],
            Rt[:, :3],
            Rt[:, 3],
            Rt,
        )

    markers = (
        observations if observations is not None else read_metashape_markers(markers_xml)
    )
    results = {}
    for label, obs in markers.items():
        obs = {k: v for k, v in obs.items() if k in views}
        if len(obs) < min_views:
            logger.debug(f"Marker {label}: only {len(obs)} view(s) in the model, skipped")
            continue

        P_list, pts_norm, names = [], [], []
        for name, uv in obs.items():
            cam, _, _, P = views[name]
            P_list.append(P)
            pts_norm.append(undistort_to_normalized(cam, [uv])[0])
            names.append(name)
        X = triangulate_nview(P_list, np.asarray(pts_norm))

        # Reprojection error with the full (distorted) camera model + cheirality
        errs, behind = [], False
        for name in names:
            cam, R, t, _ = views[name]
            if (R @ X + t)[2] <= 0:
                behind = True
            uv_proj = project_points(cam, R, t, X)[0]
            errs.append(np.linalg.norm(uv_proj - np.asarray(obs[name])))
        if behind:
            logger.warning(f"Marker {label}: triangulated behind a camera, skipped")
            continue

        results[label] = {
            "X": X,
            "n_views": len(names),
            "mean_err": float(np.mean(errs)),
            "max_err": float(np.max(errs)),
        }

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        f.write("#label,X,Y,Z,n_views,mean_reproj_err_px,max_reproj_err_px\n")
        for label, r in sorted(results.items(), key=lambda kv: kv[0]):
            X = r["X"]
            f.write(
                f"{label},{X[0]:.6f},{X[1]:.6f},{X[2]:.6f},"
                f"{r['n_views']},{r['mean_err']:.3f},{r['max_err']:.3f}\n"
            )
    logger.info(
        f"Triangulated {len(results)}/{len(markers)} {kind} -> {out_file}"
    )
    return results


# ---------------------------------------------------------------------------
# Similarity transformation and accuracy evaluation
# ---------------------------------------------------------------------------


def read_points_txt(path: Path) -> dict:
    """Read 'label,X,Y,Z[,...]' or 'label X Y Z [...]' files ('#' lines are skipped)."""
    pts = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # comma or whitespace separated
            v = [c.strip() for c in line.split(",")] if "," in line else line.split()
            pts[v[0]] = np.array([float(v[1]), float(v[2]), float(v[3])])
    return pts


def estimate_similarity(src: np.ndarray, dst: np.ndarray):
    """Least-squares similarity dst ~= s * R @ src + t (Umeyama, 1991).

    Args:
        src, dst: (N, 3) corresponding points, N >= 3 and not collinear.
    Returns:
        s (float), R (3x3), t (3,)
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    mu_src, mu_dst = src.mean(0), dst.mean(0)
    src_c, dst_c = src - mu_src, dst - mu_dst

    cov = dst_c.T @ src_c / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:  # avoid reflections
        S[2, 2] = -1
    R = U @ S @ Vt
    var_src = (src_c**2).sum() / len(src)
    s = np.trace(np.diag(D) @ S) / var_src
    t = mu_dst - s * R @ mu_src
    return s, R, t


def ransac_similarity(
    src: np.ndarray,
    dst: np.ndarray,
    threshold: float,
    max_iters: int = 2000,
    seed: int = 0,
):
    """RANSAC estimation of the similarity dst ~= s * R @ src + t.

    Minimal samples of 3 points; if the number of possible triplets is <= max_iters
    all of them are tried (deterministic), otherwise max_iters random triplets.
    A hypothesis is scored by number of inliers (3D residual <= threshold), ties broken
    by the sum of squared inlier residuals. The best inlier set is then refined with
    least squares (Umeyama) until it no longer changes.

    Returns:
        s, R, t, inlier_mask (bool array)
    """
    from itertools import combinations
    from math import comb

    n = len(src)

    def residuals(s, R, t):
        return np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)

    if comb(n, 3) <= max_iters:
        samples = combinations(range(n), 3)
    else:
        rng = np.random.default_rng(seed)
        samples = (rng.choice(n, 3, replace=False) for _ in range(max_iters))

    best_mask, best_score = None, (-1, np.inf)
    scale_ref = np.linalg.norm(src - src.mean(0), axis=1).max()
    for idx in samples:
        idx = list(idx)
        # skip (almost) collinear triplets: the rotation is not defined
        a, b, c = src[idx]
        if np.linalg.norm(np.cross(b - a, c - a)) < 1e-6 * scale_ref**2:
            continue
        s, R, t = estimate_similarity(src[idx], dst[idx])
        d = residuals(s, R, t)
        mask = d <= threshold
        score = (int(mask.sum()), float((d[mask] ** 2).sum()))
        if score[0] > best_score[0] or (
            score[0] == best_score[0] and score[1] < best_score[1]
        ):
            best_mask, best_score = mask, score

    if best_mask is None or best_mask.sum() < 3:
        logger.warning(
            "RANSAC: fewer than 3 inliers, falling back to all points. "
            "Check RANSAC_THRESHOLD."
        )
        best_mask = np.ones(n, dtype=bool)

    # Local optimization: least-squares refit on the inliers until the set is stable
    mask = best_mask
    for _ in range(20):
        s, R, t = estimate_similarity(src[mask], dst[mask])
        new_mask = residuals(s, R, t) <= threshold
        if new_mask.sum() < 3 or np.array_equal(new_mask, mask):
            break
        mask = new_mask
    s, R, t = estimate_similarity(src[mask], dst[mask])
    return s, R, t, mask


def evaluate_against_gt(
    triangulated_file: Path,
    gt_file: Path,
    out_file: Path,
    robust: bool = ROBUST_ALIGNMENT,
    threshold: float = RANSAC_THRESHOLD,
) -> dict:
    """Align the triangulated points to the ground truth with a similarity
    transformation and compute the RMSE.

    robust=False: least squares on all common points.
    robust=True:  RANSAC + least squares on the inliers; the RMSE is computed on the
                  inliers, outliers are reported with their residuals.

    Writes to out_file the transformation, per-point residuals and RMSE
    (in ground-truth units).
    """
    tri = read_points_txt(triangulated_file)
    gt = read_points_txt(gt_file)
    labels = sorted(set(tri) & set(gt), key=lambda x: (len(x), x))
    if len(labels) < 3:
        raise ValueError(
            f"At least 3 common points are needed, found {len(labels)}: {labels}"
        )
    missing = sorted(set(gt) - set(tri), key=lambda x: (len(x), x))
    if missing:
        logger.info(f"GT points not triangulated: {missing}")

    src = np.stack([tri[k] for k in labels])
    dst = np.stack([gt[k] for k in labels])

    # Plain least squares on all points (always computed, for comparison)
    s_ls, R_ls, t_ls = estimate_similarity(src, dst)
    d_ls = np.linalg.norm((s_ls * (R_ls @ src.T)).T + t_ls - dst, axis=1)
    rmse_ls = float(np.sqrt((d_ls**2).mean()))

    if robust:
        s, R, t, inliers = ransac_similarity(src, dst, threshold)
    else:
        s, R, t = s_ls, R_ls, t_ls
        inliers = np.ones(len(labels), dtype=bool)
    outliers = [k for k, ok in zip(labels, inliers) if not ok]

    aligned = (s * (R @ src.T)).T + t
    res = aligned - dst  # residuals (estimated - gt)
    dist = np.linalg.norm(res, axis=1)
    rmse_xyz = np.sqrt((res[inliers] ** 2).mean(0))
    rmse_3d = float(np.sqrt((dist[inliers] ** 2).mean()))
    median_3d = float(np.median(dist[inliers]))

    method = f"RANSAC (threshold {threshold})" if robust else "least squares"
    out_file = Path(out_file)
    with open(out_file, "w") as f:
        f.write("# Similarity transformation: X_gt = s * R @ X_rec + t\n")
        f.write(f"# method: {method}\n")
        f.write(f"# n_points: {len(labels)}, inliers: {int(inliers.sum())}\n")
        f.write(f"# outliers: {','.join(outliers) if outliers else '-'}\n")
        f.write(f"# scale: {s:.9f}\n")
        f.write("# R:\n")
        for row in R:
            f.write("#   " + " ".join(f"{v: .9f}" for v in row) + "\n")
        f.write("# t: " + " ".join(f"{v:.6f}" for v in t) + "\n")
        f.write(
            f"# RMSE X,Y,Z (inliers): {rmse_xyz[0]:.6f},{rmse_xyz[1]:.6f},{rmse_xyz[2]:.6f}\n"
        )
        f.write(f"# RMSE 3D (inliers): {rmse_3d:.6f}\n")
        f.write(f"# median 3D error (inliers): {median_3d:.6f}\n")
        f.write(
            f"# RMSE 3D least squares on all points (no outlier rejection): {rmse_ls:.6f}\n"
        )
        f.write(f"# GT points not triangulated: {','.join(missing) if missing else '-'}\n")
        f.write("#label,X_aligned,Y_aligned,Z_aligned,dX,dY,dZ,d3D,inlier\n")
        for k, a, r, d, ok in zip(labels, aligned, res, dist, inliers):
            f.write(
                f"{k},{a[0]:.6f},{a[1]:.6f},{a[2]:.6f},"
                f"{r[0]:.6f},{r[1]:.6f},{r[2]:.6f},{d:.6f},{int(ok)}\n"
            )

    if outliers:
        logger.info(
            "Outliers: "
            + ", ".join(f"{k} ({dist[labels.index(k)]:.4f})" for k in outliers)
        )
    logger.info(
        f"Similarity [{method}] on {int(inliers.sum())}/{len(labels)} points: "
        f"scale={s:.6f}, RMSE X={rmse_xyz[0]:.4f} Y={rmse_xyz[1]:.4f} "
        f"Z={rmse_xyz[2]:.4f} 3D={rmse_3d:.4f} median 3D={median_3d:.4f} "
        f"(all-points LS: {rmse_ls:.4f}) "
        f"-> {out_file}"
    )
    return {
        "labels": labels,
        "inliers": inliers,
        "outliers": outliers,
        "scale": s,
        "R": R,
        "t": t,
        "residuals": res,
        "rmse_xyz": rmse_xyz,
        "rmse_3d": rmse_3d,
        "median_3d": median_3d,
        "rmse_3d_all_ls": rmse_ls,
    }


# ---------------------------------------------------------------------------
# Ground-truth poses
# ---------------------------------------------------------------------------


def write_gt_poses(
    reconstruction_dir: Path,
    scale: float,
    R: np.ndarray,
    t: np.ndarray,
    out_file: Path,
    reference_cameras: Path = None,
) -> dict:
    """Apply the similarity X_gt = scale * R @ X_rec + t to the COLMAP poses and save them.

    For a COLMAP pose x_cam = R_c @ X_rec + t_c the transformed pose is
        R_c' = R_c @ R.T,   t_c' = scale * t_c - R_c' @ t
    and the camera center becomes C' = scale * R @ C + t.

    Output format (one image per line, comma separated):
        image,X,Y,Z,qw,qx,qy,qz
    X,Y,Z: camera center in the ground-truth reference system.
    q: rotation world -> camera (COLMAP convention, cam_from_world).

    If reference_cameras (Label,X,Y,Z, e.g. <dataset>/cameras.txt) is given, the camera
    centers are compared with it as a sanity check.
    """
    import pycolmap
    from scipy.spatial.transform import Rotation

    rec = pycolmap.Reconstruction(_largest_model_dir(reconstruction_dir))
    poses = {}
    for image in sorted(rec.images.values(), key=lambda im: im.name):
        if hasattr(image, "has_pose") and not image.has_pose:
            continue
        pose = image.cam_from_world
        pose = pose() if callable(pose) else pose
        Rt = np.asarray(pose.matrix(), dtype=np.float64)
        R_c, t_c = Rt[:, :3], Rt[:, 3]
        R_new = R_c @ R.T
        t_new = scale * t_c - R_new @ t
        C_new = -R_new.T @ t_new
        poses[image.name] = (R_new, t_new, C_new)

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        f.write("# Ground-truth poses: COLMAP poses transformed with the similarity\n")
        f.write(f"# scale: {scale:.9f}\n")
        f.write("#image,X,Y,Z,qw,qx,qy,qz  (X,Y,Z camera center; q = cam_from_world)\n")
        for name, (R_new, _, C) in poses.items():
            qx, qy, qz, qw = Rotation.from_matrix(R_new).as_quat()
            if qw < 0:  # q and -q are the same rotation: keep qw >= 0
                qx, qy, qz, qw = -qx, -qy, -qz, -qw
            f.write(
                f"{name},{C[0]:.6f},{C[1]:.6f},{C[2]:.6f},"
                f"{qw:.9f},{qx:.9f},{qy:.9f},{qz:.9f}\n"
            )
    logger.info(f"Saved {len(poses)} ground-truth poses -> {out_file}")

    if reference_cameras is not None and Path(reference_cameras).exists():
        ref = read_points_txt(reference_cameras)
        d = [
            np.linalg.norm(C - ref[Path(n).name])
            for n, (_, _, C) in poses.items()
            if Path(n).name in ref
        ]
        if d:
            logger.info(
                f"Camera centers vs {Path(reference_cameras).name} ({len(d)} images): "
                f"RMSE={np.sqrt(np.mean(np.square(d))):.4f}, max={np.max(d):.4f}"
            )
    return poses


def read_gt_poses(path: Path = GT_POSES_FILE) -> dict:
    """Read gt_poses.txt -> {image: {"C": (3,), "q": (qw, qx, qy, qz)}}."""
    poses = {}
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            v = line.strip().split(",")
            poses[v[0]] = {
                "C": np.array(v[1:4], dtype=np.float64),
                "q": np.array(v[4:8], dtype=np.float64),
            }
    return poses


def build_ground_truth() -> None:
    """Triangulate the check points, align them to gt.txt and write gt_poses.txt."""
    triangulate_markers(
        markers_xml=DATASET_DIR / "markers.xml",
        reconstruction_dir=OUTPUT_DIR / "reconstruction",
        out_file=OUTPUT_DIR / "triangulated_markers.txt",
    )
    sim = evaluate_against_gt(
        triangulated_file=OUTPUT_DIR / "triangulated_markers.txt",
        gt_file=DATASET_DIR / "gt.txt",
        out_file=OUTPUT_DIR / "gt_evaluation.txt",
    )
    write_gt_poses(
        reconstruction_dir=OUTPUT_DIR / "reconstruction",
        scale=sim["scale"],
        R=sim["R"],
        t=sim["t"],
        out_file=GT_POSES_FILE,
        reference_cameras=DATASET_DIR / "cameras.txt",
    )


# ---------------------------------------------------------------------------
# IMC 2023 pose metric
# Functions copied from test_metrics/imc_notebooks/imc2023-evaluation.ipynb.
# Only change: np.array(matrix, copy=False) -> np.asarray(matrix) in
# quaternion_from_matrix, required by NumPy >= 2 (same behaviour).
# ---------------------------------------------------------------------------


def quaternion_from_matrix(matrix):
    M = np.asarray(matrix, dtype=np.float64)[:4, :4]
    m00 = M[0, 0]
    m01 = M[0, 1]
    m02 = M[0, 2]
    m10 = M[1, 0]
    m11 = M[1, 1]
    m12 = M[1, 2]
    m20 = M[2, 0]
    m21 = M[2, 1]
    m22 = M[2, 2]

    # Symmetric matrix K.
    K = np.array(
        [
            [m00 - m11 - m22, 0.0, 0.0, 0.0],
            [m01 + m10, m11 - m00 - m22, 0.0, 0.0],
            [m02 + m20, m12 + m21, m22 - m00 - m11, 0.0],
            [m21 - m12, m02 - m20, m10 - m01, m00 + m11 + m22],
        ]
    )
    K /= 3.0

    # Quaternion is eigenvector of K that corresponds to largest eigenvalue.
    w, V = np.linalg.eigh(K)
    q = V[[3, 0, 1, 2], np.argmax(w)]

    if q[0] < 0.0:
        np.negative(q, q)
    return q


def evaluate_R_t(R_gt, t_gt, R, t, eps=1e-15):
    t = t.flatten()
    t_gt = t_gt.flatten()

    q_gt = quaternion_from_matrix(R_gt)
    q = quaternion_from_matrix(R)
    q = q / (np.linalg.norm(q) + eps)
    q_gt = q_gt / (np.linalg.norm(q_gt) + eps)
    loss_q = np.maximum(eps, (1.0 - np.sum(q * q_gt) ** 2))
    err_q = np.arccos(1 - 2 * loss_q)

    GT_SCALE = np.linalg.norm(t_gt)
    t = GT_SCALE * (t / (np.linalg.norm(t) + eps))
    err_t = min(np.linalg.norm(t_gt - t), np.linalg.norm(t_gt + t))

    return np.degrees(err_q), err_t


def compute_dR_dT(R1, T1, R2, T2):
    """Given absolute (R, T) pairs for two cameras, compute the relative pose difference, from the first."""

    dR = np.dot(R2, R1.T)
    dT = T2 - np.dot(dR, T1)
    return dR, dT


def compute_mAA(err_q, err_t, ths_q, ths_t):
    """Compute the mean average accuracy over a set of thresholds. Additionally returns the metric only over rotation and translation."""

    acc, acc_q, acc_t = [], [], []
    for th_q, th_t in zip(ths_q, ths_t):
        cur_acc_q = err_q <= th_q
        cur_acc_t = err_t <= th_t
        cur_acc = cur_acc_q & cur_acc_t

        acc.append(cur_acc.astype(np.float32).mean())
        acc_q.append(cur_acc_q.astype(np.float32).mean())
        acc_t.append(cur_acc_t.astype(np.float32).mean())
    return np.array(acc), np.array(acc_q), np.array(acc_t)


def triplet_pose_errors(result: dict, gt_poses: dict) -> list:
    """IMC relative-pose errors for all image pairs of a triplet.

    GT poses: gt_poses.txt (metric), R = cam_from_world, t = -R @ C.
    Pairs with an unregistered image get infinite errors (counted as failures).
    Returns [(img_i, img_j, err_q_deg, err_t_m), ...].
    """
    from scipy.spatial.transform import Rotation

    gt = {}
    for name, p in gt_poses.items():
        qw, qx, qy, qz = p["q"]
        R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        gt[Path(name).stem] = (R, -R @ p["C"])

    pred = result.get("poses", {})
    images = sorted(result["images"])
    errors = []
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            a, b = images[i], images[j]
            if a not in gt or b not in gt:
                continue  # no ground truth for this pair
            if a not in pred or b not in pred:
                errors.append((a, b, np.inf, np.inf))
                continue
            dR_gt, dT_gt = compute_dR_dT(*gt[a], *gt[b])
            dR, dT = compute_dR_dT(*pred[a], *pred[b])
            err_q, err_t = evaluate_R_t(dR_gt, dT_gt, dR, dT)
            errors.append((a, b, float(err_q), float(err_t)))
    return errors


def triplet_horn_mAA(result: dict, gt_poses: dict) -> dict | None:
    """IMC 2024/2025 camera-centre mAA of a triplet (imc_notebooks/metric_horn.py).

    Unregistered images count as failed cameras (NaN centres, as in IMC).
    Returns {"mAA", "err" (camera x threshold), "mean_err", "images"} or None.
    """
    import sys

    sys.path.insert(0, str(ROOT / "imc_notebooks"))
    from metric_horn import mAA_on_cameras, register_by_Horn

    if HORN_TO_DEC >= 3:
        raise ValueError("HORN_TO_DEC must be < 3 on triplets (3 cameras)")
    gt_c = {Path(n).stem: p["C"] for n, p in gt_poses.items()}
    pred = result.get("poses", {})
    images = [im for im in sorted(result["images"]) if im in gt_c]
    if len(images) < 3:
        return None
    g = np.array([gt_c[im] for im in images]).T  # 3 x n
    u = np.array([
        -pred[im][0].T @ pred[im][1] if im in pred else np.full(3, np.nan)
        for im in images
    ]).T
    ths = np.asarray(HORN_THRESHOLDS_M, dtype=float)
    if np.isfinite(u).all(axis=0).sum() < 3:
        return {"mAA": 0.0, "err": np.full((len(images), len(ths)), np.inf),
                "mean_err": np.inf, "images": images}
    model = register_by_Horn(u, g, ths, HORN_INL_CF, HORN_STRICT_CF)
    err = np.full((len(images), len(ths)), np.inf)
    err[model["valid_cams"]] = model["err"]
    m = float(mAA_on_cameras(err, ths, len(images), HORN_SKIP_THRESHOLDS, HORN_TO_DEC))
    return {"mAA": m, "err": err, "mean_err": float(np.mean(err[:, -1])), "images": images}


# ---------------------------------------------------------------------------
# Evaluation on image triplets
# ---------------------------------------------------------------------------


def _load_gt_model():
    """GT sparse reconstruction (COLMAP frame) used for covisibility and intrinsics."""
    import pycolmap

    return pycolmap.Reconstruction(_largest_model_dir(OUTPUT_DIR / "reconstruction"))


def read_gt_outliers(gt_evaluation_file: Path = OUTPUT_DIR / "gt_evaluation.txt") -> list:
    """Check points rejected as outliers when the ground truth was estimated."""
    if not Path(gt_evaluation_file).exists():
        return []
    with open(gt_evaluation_file) as f:
        for line in f:
            if line.startswith("# outliers:"):
                v = line.split(":", 1)[1].strip()
                return [] if v == "-" else [x.strip() for x in v.split(",")]
    return []


def read_synthetic_camera() -> dict:
    """Perfect pinhole of a synthetic dataset: cam0 of DATASET_DIR/cameras.yaml."""
    import yaml

    cfg = yaml.safe_load(open(DATASET_DIR / "cameras.yaml"))
    cam = cfg["cam0"]
    f, cx, cy = map(float, cam["intrinsics"])
    return {"f": f, "cx": cx, "cy": cy, "width": int(cam["width"]), "height": int(cam["height"])}


def synthetic_checkpoint_observations(out_file: Path = None) -> dict:
    """SYNTHETIC: the observations are the exact projections in markers.xml."""
    gt = read_points_txt(DATASET_DIR / "gt.txt")
    markers = read_metashape_markers(DATASET_DIR / "markers.xml")
    obs = {k: v for k, v in markers.items() if k in gt}
    if out_file is not None:
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w") as f:
            f.write("#label,image,x,y,source\n")
            for label, o in obs.items():
                for name, (u, v) in sorted(o.items()):
                    f.write(f"{label},{name},{u:.3f},{v:.3f},synthetic\n")
    logger.info(
        f"Synthetic check points: {len(obs)}, "
        f"{sum(len(o) for o in obs.values())} exact projections"
    )
    return obs


def _signed_uniform(rng: np.random.Generator, value_range) -> float:
    """Magnitude uniform in [min, max] with a random sign; 0 if the range is [0, 0]."""
    lo, hi = sorted(float(v) for v in value_range)
    if hi <= 0:
        return 0.0
    return float(rng.uniform(lo, hi) * rng.choice([-1.0, 1.0]))


def write_synthetic_triplet_model(idx: int, triplet: dict, model_dir: Path) -> None:
    """SYNTHETIC: COLMAP text model of the triplet, standing in for DIM + SfM.

    GT poses, perturbed per image with the SYNTHETIC_{OMEGA,PHI,KAPPA}_NOISE_DEG and
    SYNTHETIC_{X,Y,Z}_NOISE_M ranges, expressed in a random similarity frame
    X_model = s * R_s @ X_gt + t_s, so that the evaluation has to recover the frame
    exactly as for a real reconstruction. Camera: the perfect pinhole of cameras.yaml.
    No 3D points. The applied noise is written to <model_dir>/../../synthetic_noise.txt.
    """
    from scipy.spatial.transform import Rotation

    cam = read_synthetic_camera()
    gt_poses = read_gt_poses(GT_POSES_FILE)
    by_stem = {Path(n).stem: n for n in gt_poses}
    rng = np.random.default_rng(SYNTHETIC_SEED * 100003 + idx)

    # Random similarity (arbitrary SfM frame)
    s = float(np.exp(rng.uniform(np.log(0.2), np.log(5.0))))
    R_s = Rotation.from_rotvec(rng.uniform(-np.pi, np.pi, 3)).as_matrix()
    t_s = rng.normal(0, 10, 3)

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "cameras.txt").write_text(
        f"1 SIMPLE_PINHOLE {cam['width']} {cam['height']} "
        f"{cam['f']:.9f} {cam['cx']:.9f} {cam['cy']:.9f}\n"
    )
    lines = []
    noise_lines = [
        "# image omega_deg phi_deg kappa_deg dX_m dY_m dZ_m total_rot_deg total_shift_m\n"
    ]
    for i, stem in enumerate(triplet["images"], start=1):
        pose = gt_poses[by_stem[stem]]
        R_c, C = _rotmat_from_quat(pose["q"]), pose["C"].copy()
        # Rotation noise about the camera axes: R_noisy = Rx(omega) Ry(phi) Rz(kappa) R_c
        omega, phi, kappa = (
            _signed_uniform(rng, r)
            for r in (SYNTHETIC_OMEGA_NOISE_DEG, SYNTHETIC_PHI_NOISE_DEG, SYNTHETIC_KAPPA_NOISE_DEG)
        )
        dR = Rotation.from_euler("XYZ", [omega, phi, kappa], degrees=True)
        R_c = dR.as_matrix() @ R_c
        # Camera centre noise along the GT axes
        dC = np.array(
            [
                _signed_uniform(rng, r)
                for r in (SYNTHETIC_X_NOISE_M, SYNTHETIC_Y_NOISE_M, SYNTHETIC_Z_NOISE_M)
            ]
        )
        C = C + dC
        noise_lines.append(
            f"{stem} {omega:.4f} {phi:.4f} {kappa:.4f} {dC[0]:.4f} {dC[1]:.4f} {dC[2]:.4f} "
            f"{np.rad2deg(dR.magnitude()):.4f} {np.linalg.norm(dC):.4f}\n"
        )
        t_c = -R_c @ C
        # Pose in the model frame (same algebra as write_gt_poses)
        R_m = R_c @ R_s.T
        t_m = s * t_c - R_m @ t_s
        qx, qy, qz, qw = Rotation.from_matrix(R_m).as_quat()
        lines.append(
            f"{i} {qw:.12f} {qx:.12f} {qy:.12f} {qz:.12f} "
            f"{t_m[0]:.9f} {t_m[1]:.9f} {t_m[2]:.9f} 1 {Path(by_stem[stem]).name}\n\n"
        )
    (model_dir / "images.txt").write_text("".join(lines))
    (model_dir / "points3D.txt").write_text("")
    (model_dir.parent.parent / "synthetic_noise.txt").write_text("".join(noise_lines))
    logger.info(
        f"Triplet {idx}: synthetic model (frame scale {s:.3f}) -> {model_dir}; "
        f"pose noise per image:\n  " + "  ".join(noise_lines)
    )


def build_checkpoint_observations(out_file: Path = None) -> dict:
    """Check points image observations for the evaluation.

    - Only check points validated in the GT step are used: in gt.txt, triangulated in
      the GT reconstruction and not rejected as outliers.
    - Manual projections from markers.xml are used where available.
    - In the other registered images, the check points triangulated in the GT
      reconstruction are projected with its poses and intrinsics; kept if in front of
      the camera and inside the image by at least REPROJECTION_MARGIN px.
      Occlusions are not checked.

    Returns {label: {image_stem: (x, y)}}; also saved to out_file
    (label,image,x,y,source with source = manual | reprojected).
    With SYNTHETIC the exact projections of markers.xml are used.
    """
    if SYNTHETIC:
        return synthetic_checkpoint_observations(out_file)
    gt = read_points_txt(DATASET_DIR / "gt.txt")
    triangulated = read_points_txt(OUTPUT_DIR / "triangulated_markers.txt")
    outliers = set(read_gt_outliers())
    labels = sorted(
        (set(gt) & set(triangulated)) - outliers, key=lambda x: (len(x), x)
    )
    logger.info(
        f"Check points used for the evaluation: {labels} "
        f"(excluded GT outliers: {sorted(outliers) or '-'})"
    )

    # The check points triangulated in the GT reconstruction are reprojected with the
    # GT reconstruction poses (same frame): this is consistent with the manual
    # measurements at sub-pixel level, while reprojecting gt.txt would add the
    # residuals of the similarity (~1 cm, i.e. several pixels).
    manual = read_metashape_markers(DATASET_DIR / "markers.xml")
    rec = _load_gt_model()
    views = {}
    for im in rec.images.values():
        if hasattr(im, "has_pose") and not im.has_pose:
            continue
        pose = im.cam_from_world
        pose = pose() if callable(pose) else pose
        Rt = np.asarray(pose.matrix(), dtype=np.float64)
        views[Path(im.name).stem] = (rec.cameras[im.camera_id], Rt[:, :3], Rt[:, 3])

    obs, rows = {}, []
    for label in labels:
        obs[label] = {}
        for name, uv in manual.get(label, {}).items():
            obs[label][name] = uv
            rows.append((label, name, uv, "manual"))
        X = triangulated[label]
        for stem, (cam, R, t) in sorted(views.items()):
            if stem in obs[label] or (R @ X + t)[2] <= 0:
                continue
            u, v = project_points(cam, R, t, X)[0]
            m = REPROJECTION_MARGIN
            if m <= u <= cam.width - m and m <= v <= cam.height - m:
                obs[label][stem] = (float(u), float(v))
                rows.append((label, stem, (u, v), "reprojected"))

    if out_file is not None:
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w") as f:
            f.write("#label,image,x,y,source\n")
            for label, name, (u, v), src in rows:
                f.write(f"{label},{name},{u:.3f},{v:.3f},{src}\n")
    n_man = sum(r[3] == "manual" for r in rows)
    logger.info(
        f"Check point observations: {n_man} manual + {len(rows) - n_man} reprojected"
    )
    return obs


def read_similarity(path: Path = OUTPUT_DIR / "gt_evaluation.txt"):
    """Read scale, R, t (X_gt = s * R @ X_rec + t) from a gt_evaluation.txt header."""
    s, R, t = None, [], None
    with open(path) as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if line.startswith("# scale:"):
            s = float(line.split(":", 1)[1])
        elif line.startswith("# R:"):
            R = [[float(v) for v in lines[i + k].lstrip("#").split()] for k in (1, 2, 3)]
        elif line.startswith("# t:"):
            t = np.array(line.split(":", 1)[1].split(), dtype=np.float64)
    if s is None or len(R) != 3 or t is None:
        raise ValueError(f"No similarity found in {path}")
    return s, np.array(R), t


def build_sparse3d_checkpoints(points_file: Path, obs_file: Path) -> tuple:
    """Synthetic check points from the GT sparse point cloud (sparse3D metric).

    The GT reconstruction 3D points are transformed to the GT reference system with
    the similarity estimated on the real check points (gt_evaluation.txt). Their
    image observations are synthetic: each point is reprojected (full camera model,
    distortion included) with the GT reconstruction poses into the images of its
    track, so the observations are exactly consistent with the 3D positions.

    Saves
      points_file: id,X,Y,Z,track_length,gt_reproj_err_px   (GT reference system)
      obs_file:    id,image,x,y
    Returns (points {id: X}, observations {id: {image_stem: (x, y)}}).
    """
    s, R, t = read_similarity()
    rec = _load_gt_model()
    views = {}
    for im_id, im in rec.images.items():
        if hasattr(im, "has_pose") and not im.has_pose:
            continue
        pose = im.cam_from_world
        pose = pose() if callable(pose) else pose
        Rt = np.asarray(pose.matrix(), dtype=np.float64)
        views[im_id] = (Path(im.name).stem, rec.cameras[im.camera_id], Rt[:, :3], Rt[:, 3])

    points, obs = {}, {}
    pf, of = open(points_file, "w"), open(obs_file, "w")
    pf.write("# GT sparse points in the GT reference system (X_gt = s * R @ X_rec + t)\n")
    pf.write(f"# filters: seen by >= {SPARSE3D_MIN_TRACK} cameras, error <= {SPARSE3D_MAX_REPROJ_PX} px\n")
    pf.write("#id,X,Y,Z,track_length,gt_reproj_err_px\n")
    of.write("# Synthetic projections of the GT sparse points (GT reconstruction poses)\n")
    of.write("#id,image,x,y\n")
    for pid in sorted(rec.points3D):
        p = rec.points3D[pid]
        ids = sorted({e.image_id for e in p.track.elements} & set(views))
        if len(ids) < SPARSE3D_MIN_TRACK or p.error > SPARSE3D_MAX_REPROJ_PX:
            continue
        X_rec = np.asarray(p.xyz, dtype=np.float64)
        o = {}
        for im_id in ids:
            stem, cam, Rc, tc = views[im_id]
            if (Rc @ X_rec + tc)[2] <= 0:
                continue
            u, v = project_points(cam, Rc, tc, X_rec)[0]
            if 0 <= u < cam.width and 0 <= v < cam.height:
                o[stem] = (float(u), float(v))
        if len(o) < SPARSE3D_MIN_TRACK:
            continue
        label = str(pid)
        X = s * R @ X_rec + t
        points[label], obs[label] = X, o
        pf.write(f"{label},{X[0]:.6f},{X[1]:.6f},{X[2]:.6f},{len(o)},{p.error:.3f}\n")
        for stem, (u, v) in sorted(o.items()):
            of.write(f"{label},{stem},{u:.3f},{v:.3f}\n")
    pf.close()
    of.close()
    logger.info(
        f"sparse3D: {len(points)}/{len(rec.points3D)} GT sparse points, "
        f"{sum(len(o) for o in obs.values())} synthetic projections -> {points_file}, {obs_file}"
    )
    return points, obs


def select_triplets(observations: dict, out_file: Path) -> list:
    """Sample N_TRIPLETS covisible image triplets that see enough check points.

    Covisibility = number of GT sparse points whose track contains all three images.
    SYNTHETIC: number of synthetic check points seen by all three images, with
    MIN_TRIPLET_CHECKPOINTS as minimum (there is no sparse reconstruction).
    Returns a list of dicts {images, n_covisible, checkpoints}.
    """
    from collections import Counter
    from itertools import combinations

    covis = Counter()  # (stem, stem, stem) -> covisibility
    if SYNTHETIC:
        stems = sorted(Path(n).stem for n in read_gt_poses(GT_POSES_FILE))
        labels = list(observations)
        vis = np.array([[s_ in observations[l_] for s_ in stems] for l_ in labels])
        # only cameras that see something; vectorised over the third image
        seen = np.flatnonzero(vis.any(axis=0))
        vis_i = vis.astype(np.int32)
        for ia, a in enumerate(seen):
            for ib in range(ia + 1, len(seen)):
                b = seen[ib]
                rest = seen[ib + 1:]
                n_all = (vis_i[:, a] * vis_i[:, b]) @ vis_i[:, rest]
                for c, n_ in zip(rest[n_all > 0], n_all[n_all > 0]):
                    covis[(stems[a], stems[b], stems[c])] = int(n_)
        min_cov = MIN_TRIPLET_CHECKPOINTS
    else:
        rec = _load_gt_model()
        stem = {i: Path(im.name).stem for i, im in rec.images.items()}
        for p in rec.points3D.values():
            ids = sorted({e.image_id for e in p.track.elements})
            for tr in combinations(ids, 3):
                covis[tuple(stem[i] for i in tr)] += 1
        min_cov = MIN_TRIPLET_COVISIBLE

    covisible = []
    for names, n_cov in covis.items():
        if n_cov < min_cov:
            continue
        names = list(names)
        cps = [
            label
            for label, o in observations.items()
            if sum(n in o for n in names) >= MIN_CHECKPOINT_VIEWS
        ]
        covisible.append({"images": sorted(names), "n_covisible": n_cov, "checkpoints": cps})
    min_cp = MIN_TRIPLET_CHECKPOINTS if _use(*CHECKPOINT_METRICS) else 0
    candidates = [c for c in covisible if len(c["checkpoints"]) >= min_cp]
    logger.info(
        f"Valid triplets: {len(candidates)} (covisible: {len(covisible)}, with >= "
        f"{min_cp} check points: {len(candidates)})"
    )
    if not candidates:
        if not covisible:
            raise RuntimeError(
                "No covisible triplet: relax MIN_TRIPLET_COVISIBLE."
            )
        # Fallback: the check-point RMSE cannot be computed, but the pose (IMC) and
        # sparse3D metrics only need the GT poses and the GT sparse cloud
        logger.warning(
            f"No triplet sees >= {MIN_TRIPLET_CHECKPOINTS} check points: selecting "
            "triplets by covisibility only (check-point RMSE not available, pose and "
            "sparse3D metrics still computed)"
        )
        candidates = covisible
    candidates.sort(key=lambda c: c["images"])

    rng = np.random.default_rng(TRIPLET_SEED)
    k = min(N_TRIPLETS, len(candidates))
    if k < N_TRIPLETS:
        logger.warning(f"Only {k} valid triplets available (requested {N_TRIPLETS})")
    triplets = [candidates[i] for i in sorted(rng.choice(len(candidates), k, replace=False))]

    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        f.write("#triplet,img1,img2,img3,n_covisible_points,checkpoints\n")
        for i, t in enumerate(triplets):
            f.write(
                f"{i:02d},{','.join(t['images'])},{t['n_covisible']},"
                f"{' '.join(t['checkpoints'])}\n"
            )
    return triplets


def read_triplets(path: Path) -> list:
    triplets = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            v = line.strip().split(",")
            triplets.append(
                {"images": v[1:4], "n_covisible": int(v[4]), "checkpoints": v[5].split()}
            )
    return triplets


def run_triplet(idx: int, triplet: dict, observations: dict, sparse3d: tuple = None) -> dict:
    """DIM matching + reconstruction on one triplet, then check-point evaluation."""
    import pycolmap

    tdir = EVAL_DIR / f"triplet_{idx:02d}"
    img_dir = tdir / "images"
    run_dir = tdir / f"{EVAL_PIPELINE}_{EVAL_STRATEGY}_{EVAL_QUALITY}"
    result = {"triplet": idx, "images": triplet["images"], "status": "ok"}

    # Reuse a previous run only if it was made on the same images (the triplet list
    # may have been resampled, e.g. after changing N_TRIPLETS)
    prev = {p.stem for p in img_dir.iterdir()} if img_dir.is_dir() else set()
    stale = prev != set(triplet["images"]) or not (run_dir / "reconstruction").is_dir()
    if SYNTHETIC:
        # No images: the triplet "reconstruction" is generated from the GT poses
        # (cheap and deterministic, so it is always rewritten)
        write_synthetic_triplet_model(idx, triplet, run_dir / "reconstruction" / "0")
    elif not RUN_EVAL_RECONSTRUCTION and stale:
        logger.info(f"Triplet {idx}: no previous run on these images, running DIM")
    if not SYNTHETIC and (RUN_EVAL_RECONSTRUCTION or stale):
        # Images are symlinked, not copied
        img_dir.mkdir(parents=True, exist_ok=True)
        for f in img_dir.iterdir():
            f.unlink()
        all_imgs = {p.stem: p for p in IMAGE_DIR.iterdir()}
        for stem in triplet["images"]:
            (img_dir / all_imgs[stem].name).symlink_to(all_imgs[stem].resolve())
        try:
            extract_features(
                image_dir=img_dir,
                output_dir=run_dir,
                pipeline=EVAL_PIPELINE,
                strategy=EVAL_STRATEGY,
                quality=EVAL_QUALITY,
                tiling=EVAL_TILING,
                camera_options=DATASET_DIR / "cameras.yaml",
            )
        except Exception as e:
            logger.error(f"Triplet {idx}: matching/reconstruction failed: {e}")
            return {**result, "status": "matching_failed"}

    try:
        model_dir = _largest_model_dir(run_dir / "reconstruction")
    except (FileNotFoundError, ValueError):
        return {**result, "status": "reconstruction_failed"}
    rec = pycolmap.Reconstruction(model_dir)
    result["n_registered"] = rec.num_reg_images()
    # Estimated poses (cam_from_world, arbitrary scale) for the IMC pose metric
    result["poses"] = {}
    for im in rec.images.values():
        if hasattr(im, "has_pose") and not im.has_pose:
            continue
        pose = im.cam_from_world
        pose = pose() if callable(pose) else pose
        Rt = np.asarray(pose.matrix(), dtype=np.float64)
        result["poses"][Path(im.name).stem] = (Rt[:, :3], Rt[:, 3])

    # sparse3D: same procedure as the check points, on the synthetic GT tie points
    if sparse3d is not None:
        sp_points, sp_obs = sparse3d
        names = set(triplet["images"])
        sel = {
            k: {n: uv for n, uv in o.items() if n in names}
            for k, o in sp_obs.items()
            if sum(n in o for n in names) >= MIN_CHECKPOINT_VIEWS
        }
        sp_gt = run_dir / "sparse3d_gt.txt"
        with open(sp_gt, "w") as f:
            f.write("#id,X,Y,Z\n")
            for k in sel:
                X = sp_points[k]
                f.write(f"{k},{X[0]:.6f},{X[1]:.6f},{X[2]:.6f}\n")
        sp_tri = triangulate_markers(
            markers_xml=None,
            reconstruction_dir=run_dir / "reconstruction",
            out_file=run_dir / "triangulated_sparse3d.txt",
            observations=sel,
            kind="sparse3D points",
        )
        result["n_sparse3d"] = len(sp_tri)
        if len(sp_tri) >= 3:
            ev_sp = evaluate_against_gt(
                triangulated_file=run_dir / "triangulated_sparse3d.txt",
                gt_file=sp_gt,
                out_file=run_dir / "sparse3d_evaluation.txt",
                robust=False,
            )
            result["sparse3d_rmse_xyz"] = ev_sp["rmse_xyz"]
            result["sparse3d_rmse_3d"] = ev_sp["rmse_3d"]
            result["sparse3d_dist"] = np.linalg.norm(ev_sp["residuals"], axis=1)
            result["sparse3d_median_3d"] = float(np.median(result["sparse3d_dist"]))
            result["sparse3d_mAA"], _ = sparse3d_mAA(result["sparse3d_dist"])

    if not _use(*CHECKPOINT_METRICS):
        return result
    cp_obs = {k: observations[k] for k in triplet["checkpoints"]}
    if SYNTHETIC and SYNTHETIC_PIXEL_NOISE_PX > 0:
        rng = np.random.default_rng(SYNTHETIC_SEED * 100003 + 50000 + idx)
        cp_obs = {
            k: {
                n: tuple(np.asarray(uv) + rng.normal(0, SYNTHETIC_PIXEL_NOISE_PX, 2))
                for n, uv in sorted(o.items())
            }
            for k, o in cp_obs.items()
        }
    tri = triangulate_markers(
        markers_xml=None,
        reconstruction_dir=run_dir / "reconstruction",
        out_file=run_dir / "triangulated_markers.txt",
        observations=cp_obs,
        kind="check points",
    )
    result["n_checkpoints"] = len(tri)
    if len(tri) < 3:
        # Not enough check points for a similarity: no check-point RMSE, but the
        # triplet is still evaluated with the pose and sparse3D metrics
        logger.warning(
            f"Triplet {idx}: {len(tri)} check point(s) triangulated, check-point RMSE "
            "not computed"
        )
        return result
    reproj = float(np.mean([r["mean_err"] for r in tri.values()]))
    result["checkpoint_reproj_px"] = reproj
    # SYNTHETIC: large reprojection errors are the injected pose noise, not a failure
    if reproj > MAX_CHECKPOINT_REPROJ_PX and not SYNTHETIC:
        logger.warning(
            f"Triplet {idx}: check points mean reprojection error {reproj:.1f} px "
            f"> {MAX_CHECKPOINT_REPROJ_PX} px: reconstruction flagged as degenerate"
        )
        result["status"] = "degenerate"

    # No outlier rejection: the RMSE must reflect all check points of the triplet
    ev = evaluate_against_gt(
        triangulated_file=run_dir / "triangulated_markers.txt",
        gt_file=DATASET_DIR / "gt.txt",
        out_file=run_dir / "gt_evaluation.txt",
        robust=False,
    )
    return {
        **result,
        "scale": ev["scale"],
        "rmse_xyz": ev["rmse_xyz"],
        "rmse_3d": ev["rmse_3d"],
        "median_3d": ev["median_3d"],
    }


def run_evaluation() -> list:
    """Sample triplets, run them and write evaluation/evaluation_summary.txt."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    observations = build_checkpoint_observations(EVAL_DIR / "checkpoint_observations.txt")
    logger.info(f"Metrics: {', '.join(m_ for m_ in ALL_METRICS if _use(m_))}")
    sparse3d = None
    if _use("sparse3d_median", "sparse3d_rmse", "sparse3d_mAA"):
        sparse3d = build_sparse3d_checkpoints(
            EVAL_DIR / "sparse3d_points.txt", EVAL_DIR / "sparse3d_observations.txt"
        )
    if _use("sparse3d_mAA"):
        logger.info(
            f"sparse3D mAA thresholds (GSD {GSD:g} m, {SPARSE3D_N_THRESHOLDS} log-spaced "
            f"in [GSD/{SPARSE3D_TH_BETTER:g}, {SPARSE3D_TH_WORSE:g}*GSD]) [m]: "
            + " ".join(f"{th:.4f}" for th in sparse3d_thresholds())
        )

    triplets_file = EVAL_DIR / "triplets.txt"
    triplets = None
    # SYNTHETIC: always resampled (cheap, and the check points may have been regenerated)
    if not SYNTHETIC and not RUN_EVAL_RECONSTRUCTION and triplets_file.exists():
        triplets = read_triplets(triplets_file)
        if len(triplets) == N_TRIPLETS:
            logger.info(f"Reusing {len(triplets)} triplets from {triplets_file}")
        else:
            logger.info(
                f"{triplets_file} has {len(triplets)} triplets, N_TRIPLETS={N_TRIPLETS}: "
                "resampling"
            )
            triplets = None
    if triplets is None:
        triplets = select_triplets(observations, triplets_file)

    results = []
    for i, t in enumerate(triplets):
        logger.info(f"=== Triplet {i:02d}: {t['images']} ===")
        results.append(run_triplet(i, t, observations, sparse3d))

    # IMC 2023 pose metric
    gt_poses = read_gt_poses(GT_POSES_FILE)
    ths_q, ths_t = np.array(ROT_THRESHOLDS_DEG), np.array(TRANS_THRESHOLDS_M)
    all_q, all_t = [], []
    pose_file = EVAL_DIR / "pose_errors.txt"
    use_pose = _use("pose_mAA", "pose_mAA_q", "pose_mAA_t")
    with open(pose_file if use_pose else os.devnull, "w") as f:
        f.write("# IMC 2023 relative pose errors (translation rescaled to GT length)\n")
        f.write("#triplet,img_i,img_j,err_q_deg,err_t_m\n")
        for r in results if use_pose else []:
            errs = triplet_pose_errors(r, gt_poses)
            eq = np.array([e[2] for e in errs])
            et = np.array([e[3] for e in errs])
            all_q += list(eq)
            all_t += list(et)
            for a, b, q, t in errs:
                f.write(f"{r['triplet']:02d},{a},{b},{q:.6f},{t:.6f}\n")
            if errs:
                acc, acc_q, acc_t = compute_mAA(eq, et, ths_q, ths_t)
                r["mAA_q"] = float(np.mean(acc_q))
                r["mAA_t"] = float(np.mean(acc_t))
                r["mAA"] = float(np.mean(acc))
                r["mean_err_q"] = float(np.mean(eq))
                r["mean_err_t"] = float(np.mean(et))
    all_q, all_t = np.array(all_q), np.array(all_t)
    if use_pose and len(all_q):
        acc, acc_q, acc_t = compute_mAA(all_q, all_t, ths_q, ths_t)
        logger.info(
            f"IMC pose metric on {len(all_q)} pairs: mAA={np.mean(acc):.4f}, "
            f"mAA_q={np.mean(acc_q):.4f}, mAA_t={np.mean(acc_t):.4f} -> {pose_file}"
        )

    # IMC 2024/2025 camera-centre (Horn) metric
    if _use("horn_mAA"):
        horn_file = EVAL_DIR / "horn_errors.txt"
        with open(horn_file, "w") as f:
            f.write(
                "# IMC 2024/25 camera-centre errors [m] after Horn registration, one model "
                "per threshold; thresholds [m]: "
                + " ".join(f"{t:g}" for t in HORN_THRESHOLDS_M)
                + f"; skip {HORN_SKIP_THRESHOLDS}, to_dec {HORN_TO_DEC}\n"
            )
            f.write("#triplet,image," + ",".join(f"err_th{t:g}" for t in HORN_THRESHOLDS_M) + "\n")
            for r in results:
                h = triplet_horn_mAA(r, gt_poses)
                if h is None:
                    continue
                r["horn_mAA"], r["horn_mean_err"] = h["mAA"], h["mean_err"]
                for im, e in zip(h["images"], h["err"]):
                    f.write(f"{r['triplet']:02d},{im}," + ",".join(f"{v:.6f}" for v in e) + "\n")
        vals = [r["horn_mAA"] for r in results if "horn_mAA" in r]
        if vals:
            logger.info(
                f"IMC 2024/25 camera-centre (Horn) mAA on {len(vals)} triplets: "
                f"mean {np.mean(vals):.4f} -> {horn_file}"
            )

    summary = EVAL_DIR / "evaluation_summary.txt"
    with open(summary, "w") as f:
        f.write(
            f"# pipeline: {EVAL_PIPELINE}, strategy: {EVAL_STRATEGY}, "
            f"quality: {EVAL_QUALITY}, tiling: {EVAL_TILING}\n"
        )
        f.write("# RMSE after least-squares similarity on all triangulated check points\n")
        f.write(
            "# sparse3D: same RMSE on the GT sparse points (synthetic check points, "
            "see sparse3d_points.txt / sparse3d_observations.txt)\n"
        )
        f.write(
            "# mAA_q / mAA_t / mAA: IMC 2023 mean average accuracy on the 3 pairs of the "
            "triplet (rotation only / translation only / both), thresholds (deg, m): "
            + " ".join(f"({q:g},{t:g})" for q, t in zip(ROT_THRESHOLDS_DEG, TRANS_THRESHOLDS_M))
            + "\n"
        )
        f.write(
            "#triplet,img1,img2,img3,n_registered,n_checkpoints,checkpoint_reproj_px,"
            "scale,rmse_x,rmse_y,rmse_z,rmse_3d,median_3d,n_sparse3d,sparse3d_median_3d,sparse3d_rmse_x,"
            "sparse3d_rmse_y,sparse3d_rmse_z,sparse3d_rmse_3d,sparse3d_mAA,mAA_q,mAA_t,mAA,horn_mAA,status\n"
        )
        for r in results:
            if "rmse_3d" in r:
                m = (
                    f"{r['scale']:.6f},{r['rmse_xyz'][0]:.6f},{r['rmse_xyz'][1]:.6f},"
                    f"{r['rmse_xyz'][2]:.6f},{r['rmse_3d']:.6f},{r['median_3d']:.6f}"
                )
            else:
                m = ",,,,,"
            if "sparse3d_rmse_3d" in r:
                sx = r["sparse3d_rmse_xyz"]
                sp = (
                    f"{r['n_sparse3d']},{r['sparse3d_median_3d']:.6f},"
                    f"{sx[0]:.6f},{sx[1]:.6f},{sx[2]:.6f},"
                    f"{r['sparse3d_rmse_3d']:.6f},{r['sparse3d_mAA']:.3f}"
                )
            else:
                sp = f"{r.get('n_sparse3d', '')},,,,,,"
            rp = r.get("checkpoint_reproj_px")
            pm = (
                f"{r['mAA_q']:.3f},{r['mAA_t']:.3f},{r['mAA']:.3f}"
                if "mAA" in r
                else ",,"
            )
            f.write(
                f"{r['triplet']:02d},{','.join(r['images'])},"
                f"{r.get('n_registered', '')},{r.get('n_checkpoints', '')},"
                f"{'' if rp is None else f'{rp:.3f}'},{m},{sp},{pm},"
                f"{'' if 'horn_mAA' not in r else format(r['horn_mAA'], '.3f')},{r['status']}\n"
            )
        ok = [r["rmse_3d"] for r in results if r["status"] == "ok" and "rmse_3d" in r]
        n_ok = sum(r["status"] == "ok" for r in results)
        f.write(f"# triplets ok: {n_ok}/{len(results)} (with check-point RMSE: {len(ok)})\n")
        if ok:
            f.write(
                f"# RMSE 3D on 'ok' triplets: mean {np.mean(ok):.6f}, "
                f"median {np.median(ok):.6f}, max {np.max(ok):.6f}\n"
            )
        ok_cm = [r["median_3d"] for r in results if r["status"] == "ok" and "median_3d" in r]
        if ok_cm:
            f.write(
                f"# check points median 3D error on 'ok' triplets: mean {np.mean(ok_cm):.6f}, "
                f"median {np.median(ok_cm):.6f}, max {np.max(ok_cm):.6f}\n"
            )
        ok_sp = [
            r["sparse3d_rmse_3d"]
            for r in results
            if r["status"] == "ok" and "sparse3d_rmse_3d" in r
        ]
        if ok_sp:
            f.write(
                f"# sparse3D RMSE 3D on 'ok' triplets: mean {np.mean(ok_sp):.6f}, "
                f"median {np.median(ok_sp):.6f}, max {np.max(ok_sp):.6f}\n"
            )
        ok_md = [
            r["sparse3d_median_3d"]
            for r in results
            if r["status"] == "ok" and "sparse3d_median_3d" in r
        ]
        if ok_md:
            f.write(
                f"# sparse3D median 3D on 'ok' triplets: mean {np.mean(ok_md):.6f}, "
                f"median {np.median(ok_md):.6f}, max {np.max(ok_md):.6f}\n"
            )
        all_d = [r["sparse3d_dist"] for r in results if "sparse3d_dist" in r]
        if all_d:
            m_all, acc_sp = sparse3d_mAA(np.concatenate(all_d))
            f.write(
                f"# sparse3D mAA (GSD {GSD:g} m), thresholds [m]: "
                + " ".join(f"{th:.4f}" for th in sparse3d_thresholds())
                + "\n#   accuracy per threshold, all points: "
                + " ".join(f"{a:.3f}" for a in acc_sp)
                + f"\n#   mAA all points: {m_all:.4f}, mean over triplets: "
                f"{np.mean([r['sparse3d_mAA'] for r in results if 'sparse3d_mAA' in r]):.4f}\n"
            )
            logger.info(
                f"sparse3D mAA on {len(np.concatenate(all_d))} points (GSD {GSD:g} m): "
                f"mAA={m_all:.4f}, accuracy per threshold: "
                + " ".join(f"{x:.3f}" for x in acc_sp)
            )
        if use_pose and len(all_q):
            f.write(
                f"# IMC 2023 pose metric, all triplets ({len(all_q)} pairs), "
                f"thresholds (deg, m): "
                + " ".join(f"({q:g},{t:g})" for q, t in zip(ths_q, ths_t))
                + "\n"
            )
            f.write("#   accuracy per threshold:   " + " ".join(f"{a:.3f}" for a in acc) + "\n")
            f.write("#   rotation only:            " + " ".join(f"{a:.3f}" for a in acc_q) + "\n")
            f.write("#   translation only:         " + " ".join(f"{a:.3f}" for a in acc_t) + "\n")
            f.write(
                f"#   mAA={np.mean(acc):.4f}, mAA_q={np.mean(acc_q):.4f}, "
                f"mAA_t={np.mean(acc_t):.4f}\n"
            )
        f.write(f"# metrics computed: {', '.join(m_ for m_ in ALL_METRICS if _use(m_))}\n")
    logger.info(f"Evaluation summary -> {summary}")

    plot_ranking(results, EVAL_DIR / "ranking.png")
    plot_metrics_by_triplet(results, EVAL_DIR / "metrics_by_triplet.png")
    plot_triplet_cameras(triplets, gt_poses, EVAL_DIR / "triplets")
    return results


def _rotmat_from_quat(q: np.ndarray) -> np.ndarray:
    """(qw, qx, qy, qz) -> 3x3 rotation matrix."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def plot_triplet_cameras(triplets: list, gt_poses: dict, out_dir: Path) -> None:
    """One png per triplet: all GT cameras (blue) and the triplet cameras (red).

    Each camera is drawn as its centre plus an arrow along the viewing direction
    (camera +Z axis in world, i.e. R^T [0, 0, 1]). Left panel: 3D view; right panel:
    top view (X-Y). GT check points from gt.txt are drawn as context, the ones seen
    by the triplet are highlighted.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(gt_poses)
    stem_to_name = {Path(n).stem: n for n in names}
    C = np.array([gt_poses[n]["C"] for n in names])
    D = np.array([_rotmat_from_quat(gt_poses[n]["q"]).T @ [0, 0, 1] for n in names])
    gt_pts = read_points_txt(DATASET_DIR / "gt.txt")
    P = np.array(list(gt_pts.values()))

    # common origin so axis ticks stay readable
    origin = np.floor(np.vstack([C, P]).min(axis=0))
    C0, P0 = C - origin, P - origin
    extent = np.ptp(np.vstack([C0, P0]), axis=0).max()
    L = 0.08 * extent  # arrow length
    blue, red = "#257de0", "#ec4646"

    for i, t in enumerate(triplets):
        sel = [stem_to_name.get(Path(s).stem) for s in t["images"]]
        mask = np.array([n in sel for n in names])
        seen = set(t.get("checkpoints", []))
        pmask = np.array([k in seen for k in gt_pts])

        fig = plt.figure(figsize=(13, 6))
        ax3 = fig.add_subplot(1, 2, 1, projection="3d")
        ax2 = fig.add_subplot(1, 2, 2)

        for m, col, lw, z, lab in [
            (~mask, blue, 1.0, 2, f"cameras ({(~mask).sum()})"),
            (mask, red, 2.0, 4, "triplet cameras"),
        ]:
            c, d = C0[m], D[m]
            ax3.scatter(*c.T, color=col, s=14 if col == blue else 30, depthshade=False, label=lab)
            ax3.quiver(*c.T, *(d * L).T, color=col, linewidth=lw, arrow_length_ratio=0.25)
            ax2.scatter(c[:, 0], c[:, 1], color=col, s=14 if col == blue else 30, zorder=z, label=lab)
            ax2.quiver(
                c[:, 0], c[:, 1], d[:, 0] * L, d[:, 1] * L, color=col, angles="xy",
                scale_units="xy", scale=1, width=0.003 if col == blue else 0.005, zorder=z,
            )

        for pm, col, lab in [(~pmask, "#9c9c9c", "check points"), (pmask, "#1a1a1a", "check points seen by triplet")]:
            if pm.any():
                ax3.scatter(*P0[pm].T, marker="^", color=col, s=25, depthshade=False, label=lab)
                ax2.scatter(P0[pm, 0], P0[pm, 1], marker="^", color=col, s=25, zorder=3, label=lab)

        for n in np.array(names)[mask]:
            c = gt_poses[n]["C"] - origin
            ax2.annotate(Path(n).stem, c[:2], xytext=(4, 4), textcoords="offset points",
                         color=red, fontsize=8, zorder=5)

        # equal aspect
        allp = np.vstack([C0, P0])
        mid = (allp.max(0) + allp.min(0)) / 2
        r = extent / 2 * 1.1
        ax3.set_xlim(mid[0] - r, mid[0] + r)
        ax3.set_ylim(mid[1] - r, mid[1] + r)
        ax3.set_zlim(mid[2] - r, mid[2] + r)
        ax3.set_box_aspect((1, 1, 1))
        ax3.set_xlabel("X [m]"); ax3.set_ylabel("Y [m]"); ax3.set_zlabel("Z [m]")
        ax3.set_title("3D view")
        ax2.set_aspect("equal")
        ax2.grid(color="#e6e6e6", linewidth=0.6)
        ax2.set_xlabel("X [m]"); ax2.set_ylabel("Y [m]")
        ax2.set_title("Top view (X-Y)")
        ax2.legend(loc="best", fontsize=8, frameon=False)
        fig.suptitle(
            f"Triplet {i:02d}: {' · '.join(Path(s).stem for s in t['images'])}   "
            f"(origin = {origin[0]:.0f}, {origin[1]:.0f}, {origin[2]:.0f})",
            fontsize=11,
        )
        fig.tight_layout()
        fig.savefig(out_dir / f"triplet_{i:02d}.png", dpi=150)
        plt.close(fig)
    logger.info(f"Triplet camera plots -> {out_dir}")


def metric_correlations(results: list, errors: list, accuracies: list) -> list:
    """Spearman and Pearson correlation, across triplets, between every active 3D error
    metric and every active mAA metric. Only triplets with both values finite are used.
    Also written to EVAL_DIR/metric_correlations.txt and logged."""
    from scipy.stats import pearsonr, spearmanr

    out = []
    for e_code, e_label, e_key, *_ in errors:
        if not _use(e_code):
            continue
        for a_code, a_label, a_key, *_ in accuracies:
            if not _use(a_code):
                continue
            pairs = np.array(
                [
                    (r.get(e_key), r.get(a_key))
                    for r in results
                    if r.get(e_key) is not None and r.get(a_key) is not None
                ],
                dtype=float,
            ).reshape(-1, 2)
            pairs = pairs[np.all(np.isfinite(pairs), axis=1)]
            c = {"error_label": e_label, "acc_label": a_label, "n": len(pairs),
                 "spearman": np.nan, "spearman_p": np.nan, "pearson": np.nan,
                 "pearson_p": np.nan}
            if len(pairs) >= 3 and np.ptp(pairs[:, 0]) > 0 and np.ptp(pairs[:, 1]) > 0:
                s = spearmanr(pairs[:, 0], pairs[:, 1])
                p = pearsonr(pairs[:, 0], pairs[:, 1])
                c.update(spearman=float(s[0]), spearman_p=float(s[1]),
                         pearson=float(p[0]), pearson_p=float(p[1]))
            out.append(c)
    if out:
        txt = ["# error_metric | mAA_metric | n | spearman_rho | spearman_p | pearson_r | pearson_p"]
        for c in out:
            txt.append(
                f"{c['error_label']} | {c['acc_label']} | {c['n']} | {c['spearman']:.4f} | "
                f"{c['spearman_p']:.3g} | {c['pearson']:.4f} | {c['pearson_p']:.3g}"
            )
        (EVAL_DIR / "metric_correlations.txt").write_text("\n".join(txt) + "\n")
        logger.info("Metric correlations (across triplets):\n  " + "\n  ".join(txt))
    return out


def plot_metrics_by_triplet(results: list, out_file: Path) -> None:
    """Metric values per triplet (x = triplet, one line per metric).

    Two panels sharing the x axis, since the units differ: 3D errors [m] on a log
    scale (top) and mAA metrics in [0, 1] (bottom). Only metrics in METRICS are drawn.
    Triplets whose status is not 'ok' are shaded.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # (code, label, result key, colour, marker) - colour follows the metric
    errors = [
        ("checkpoint_rmse", "RMSE 3D check points", "rmse_3d", "#257de0", "o"),
        ("checkpoint_median", "median 3D check points", "median_3d", "#ee7fac", "D"),
        ("sparse3d_median", "median 3D sparse3D", "sparse3d_median_3d", "#00b894", "s"),
        ("sparse3d_rmse", "RMSE 3D sparse3D", "sparse3d_rmse_3d", "#f47230", "D"),
    ]
    accuracies = [
        ("sparse3d_mAA", "mAA sparse3D", "sparse3d_mAA", "#6a4ce2", "v"),
        ("pose_mAA", "mAA rot. + transl.", "mAA", "#ec4647", "o"),
        ("pose_mAA_q", "mAA rotation", "mAA_q", "#f2a600", "^"),
        ("pose_mAA_t", "mAA translation", "mAA_t", "#008a17", "s"),
        ("horn_mAA", "mAA camera centres (Horn)", "horn_mAA", "#00b894", "D"),
    ]
    panels = [
        (title, [m_ for m_ in group if _use(m_[0])], log)
        for title, group, log in [
            ("3D error [m]", errors, True),
            ("mean average accuracy", accuracies, False),
        ]
    ]
    panels = [pn for pn in panels if pn[1]]
    if not panels:
        logger.warning("No metric to plot: metrics_by_triplet plot skipped")
        return

    text_primary, text_secondary, grid = "#191919", "#666666", "#e6e6e6"
    n = len(results)
    x = np.arange(n)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(max(8, 0.45 * n + 3), 3.6 * len(panels) + 0.8),
        sharex=True, squeeze=False,
    )
    axes = axes[:, 0]
    for ax, (title, group, log) in zip(axes, panels):
        for i, r in enumerate(results):
            if r["status"] != "ok":
                ax.axvspan(i - 0.5, i + 0.5, color="#f0f0f0", zorder=0, lw=0)
        for _, label, key, color, marker in group:
            y = np.array(
                [r.get(key, np.nan) if r.get(key) is not None else np.nan for r in results],
                dtype=float,
            )
            if key == "mAA":
                # often identical to mAA rotation: hollow, larger markers keep it visible
                ax.plot(x, y, color=color, lw=3.5, marker=marker, ms=13, mfc="white",
                        mec=color, mew=2, label=label, zorder=2)
            else:
                ax.plot(x, y, color=color, lw=2, marker=marker, ms=8, mfc=color,
                        mec="white", mew=1.5, label=label, zorder=3)
        if log:
            # log scale only when values span more than a factor 10
            vals = np.array(
                [r.get(m_[2]) for m_ in group for r in results if r.get(m_[2]) is not None],
                dtype=float,
            )
            vals = vals[np.isfinite(vals) & (vals > 0)]
            if len(vals) and vals.max() / vals.min() > 10:
                from matplotlib.ticker import FuncFormatter

                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            else:
                ax.set_ylim(bottom=0)
        else:
            ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel(title, color=text_primary)
        ax.grid(axis="y", color=grid, lw=0.8, zorder=0)
        ax.grid(axis="x", visible=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#9c9c9c")
        ax.tick_params(colors=text_secondary)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)

    # Correlation between each 3D error metric and each mAA metric across triplets
    corr = metric_correlations(results, errors, accuracies)
    if corr:
        short = {"RMSE 3D check points": "RMSE", "median 3D check points": "median",
                 "median 3D sparse3D": "med sp3D", "RMSE 3D sparse3D": "RMSE sp3D",
                 "mAA rot. + transl.": "mAA", "mAA rotation": "mAA rot",
                 "mAA translation": "mAA transl", "mAA camera centres (Horn)": "mAA Horn",
                 "mAA sparse3D": "mAA sp3D"}
        n_txt = ", ".join(sorted({str(c["n"]) for c in corr}))
        labs = [f"{short.get(c['error_label'], c['error_label'])} vs "
                f"{short.get(c['acc_label'], c['acc_label'])}" for c in corr]
        wl = max(len(l_) for l_ in labs) + 1
        lines = [f"Correlation across triplets (n={n_txt})",
                 f"{'':<{wl}}{'Spearman ρ':>10} {'p':>6} {'Pearson r':>10}"]
        for lab, c in zip(labs, corr):
            if c["n"] < 3 or not np.isfinite(c["spearman"]):
                lines.append(f"{lab:<{wl}}{'n/a':>10}")
            else:
                lines.append(f"{lab:<{wl}}{c['spearman']:>+10.2f} {c['spearman_p']:>6.2g} "
                             f"{c['pearson']:>+10.2f}")
        lines.append("ρ ≈ -1: lower error ↔ higher mAA")
    else:
        lines = []

    # SYNTHETIC: noise settings of the run (top panel, below the legend)
    if SYNTHETIC:
        rng_txt = lambda r: f"[{r[0]:g}, {r[1]:g}]"
        noise = [
            "Synthetic noise per image",
            "(uniform in range, random sign)",
            f"omega {rng_txt(SYNTHETIC_OMEGA_NOISE_DEG)} deg",
            f"phi   {rng_txt(SYNTHETIC_PHI_NOISE_DEG)} deg",
            f"kappa {rng_txt(SYNTHETIC_KAPPA_NOISE_DEG)} deg",
            f"X     {rng_txt(SYNTHETIC_X_NOISE_M)} m",
            f"Y     {rng_txt(SYNTHETIC_Y_NOISE_M)} m",
            f"Z     {rng_txt(SYNTHETIC_Z_NOISE_M)} m",
            f"pixel σ {SYNTHETIC_PIXEL_NOISE_PX:g} px",
        ]
        if len(axes) > 1:
            axes[0].text(1.01, 0.0, "\n".join(noise), transform=axes[0].transAxes,
                         ha="left", va="bottom", fontsize=8, color=text_primary,
                         family="DejaVu Sans Mono", linespacing=1.3)
        else:
            lines = noise + [""] + lines
    if lines:
        axes[-1].text(1.01, 0.0, "\n".join(lines), transform=axes[-1].transAxes,
                      ha="left", va="bottom", fontsize=8, color=text_primary,
                      family="DejaVu Sans Mono", linespacing=1.3)

    labels = []
    for r in results:
        lab = f"T{r['triplet']:02d}"
        if r["status"] != "ok":
            lab += "*"
        labels.append(lab)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(labels, rotation=90 if n > 15 else 0)
    axes[-1].set_xlabel("triplet", color=text_primary)
    axes[-1].set_xlim(-0.6, n - 0.4)
    fig.suptitle(
        f"Metrics per triplet ({EVAL_PIPELINE}, quality {EVAL_QUALITY})",
        x=0.01, ha="left", fontsize=11, fontweight="bold", color=text_primary,
    )
    if any(r["status"] != "ok" for r in results):
        fig.text(0.01, 0.005, "* shaded: triplet status not 'ok' (e.g. degenerate)",
                 color=text_secondary, fontsize=8, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(out_file, dpi=200, facecolor="white")
    plt.close(fig)
    logger.info(f"Metrics per triplet plot -> {out_file}")


def plot_ranking(results: list, out_file: Path) -> None:
    """Bump chart: rank of each triplet under each metric (1 = best).

    Metrics: RMSE 3D (lower is better), mAA rotation, mAA translation, mAA (higher is
    better). Ties are broken with the underlying mean errors: mAA_q by the mean
    rotation error, mAA_t by the mean translation error, mAA by the mean rotation
    then translation error. Triplets without a metric are ranked last.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INF = np.inf
    rs = [r for r in results]
    n = len(rs)

    def get(r, k):
        v = r.get(k)
        return INF if v is None or not np.isfinite(v) else v

    # (metric code, column title, sort key per triplet: smaller = better)
    metrics = [
        ("checkpoint_rmse", "RMSE 3D\ncheck points", lambda r: (get(r, "rmse_3d"),)),
        ("checkpoint_median", "median 3D\ncheck points", lambda r: (get(r, "median_3d"),)),
        ("sparse3d_median", "median 3D\nsparse3D",
         lambda r: (get(r, "sparse3d_median_3d"),)),
        ("sparse3d_rmse", "RMSE 3D\nsparse3D", lambda r: (get(r, "sparse3d_rmse_3d"),)),
        ("sparse3d_mAA", "mAA\nsparse3D",
         lambda r: (-r.get("sparse3d_mAA", -INF), get(r, "sparse3d_rmse_3d"))),
        ("pose_mAA", "mAA\nrot. + transl.",
         lambda r: (-r.get("mAA", -INF), get(r, "mean_err_q"), get(r, "mean_err_t"))),
        ("pose_mAA_q", "mAA\nrotation",
         lambda r: (-r.get("mAA_q", -INF), get(r, "mean_err_q"))),
        ("pose_mAA_t", "mAA\ntranslation",
         lambda r: (-r.get("mAA_t", -INF), get(r, "mean_err_t"))),
        ("horn_mAA", "mAA camera\ncentres (Horn)",
         lambda r: (-r.get("horn_mAA", -INF), get(r, "horn_mean_err"))),
    ]
    # Hide RMSE check points when no triplet has it (e.g. check points too sparse)
    has_cp_rmse = any("rmse_3d" in r for r in rs)
    metrics = [
        (title, key)
        for code, title, key in metrics
        if _use(code) and (code not in CHECKPOINT_METRICS or has_cp_rmse)
    ]
    if not metrics:
        logger.warning("No metric to plot: ranking plot skipped")
        return
    ranks = np.zeros((n, len(metrics)), dtype=int)
    for j, (_, key) in enumerate(metrics):
        order = sorted(range(n), key=lambda i: key(rs[i]) + (rs[i]["triplet"],))
        for rank, i in enumerate(order, start=1):
            ranks[i, j] = rank

    # Reference categorical palette (fixed order, colour follows the triplet).
    # More than 8 'ok' triplets: colours repeat with a dashed line.
    # Non-ok triplets: neutral grey, dashed.
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600",
               "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    text_primary, text_secondary, grid = "#191919", "#666666", "#e6e6e6"
    styles, k = [], 0
    for r in rs:
        if r["status"] != "ok":
            styles.append(("#9c9c9c", (0, (4, 2))))
        else:
            styles.append((palette[k % 8], "-" if k < 8 else (0, (4, 2))))
            k += 1

    # Value table columns (metric code, title, formatter)
    def fmt(r, k, f):
        v = r.get(k)
        return "-" if v is None or not np.isfinite(v) else format(v, f)

    table = [
        (CHECKPOINT_METRICS, "check\npoints", lambda r: str(r.get("n_checkpoints", "-"))),
        ("checkpoint_rmse", "RMSE 3D\n[m]", lambda r: fmt(r, "rmse_3d", ".4f")),
        ("checkpoint_median", "median 3D\n[m]", lambda r: fmt(r, "median_3d", ".4f")),
        (("sparse3d_median", "sparse3d_rmse", "sparse3d_mAA"), "sparse3D\npoints",
         lambda r: str(r.get("n_sparse3d", "-"))),
        ("sparse3d_median", "sparse3D\nmedian [m]",
         lambda r: fmt(r, "sparse3d_median_3d", ".4f")),
        ("sparse3d_rmse", "sparse3D\nRMSE [m]", lambda r: fmt(r, "sparse3d_rmse_3d", ".4f")),
        ("sparse3d_mAA", "sparse3D\nmAA", lambda r: fmt(r, "sparse3d_mAA", ".3f")),
        ("pose_mAA", "mAA\nrot. + transl.", lambda r: fmt(r, "mAA", ".3f")),
        ("pose_mAA_q", "mAA\nrotation", lambda r: fmt(r, "mAA_q", ".3f")),
        ("pose_mAA_t", "mAA\ntranslation", lambda r: fmt(r, "mAA_t", ".3f")),
        ("horn_mAA", "mAA\nHorn", lambda r: fmt(r, "horn_mAA", ".3f")),
    ]
    table = [
        (title, val)
        for code, title, val in table
        if _use(*([code] if isinstance(code, str) else code))
        and not (title in ("RMSE 3D\n[m]", "median 3D\n[m]") and not has_cp_rmse)
    ]

    # Figure width follows the number of columns (~1.5 in per data unit)
    x = np.arange(len(metrics))
    tx0, tdx = x[-1] + 1.1, 0.68  # right edge of the first value column, spacing
    tcols = tx0 + tdx * np.arange(len(table))
    span = (tcols[-1] if len(table) else x[-1] + 0.6) + 0.05 + 0.15
    left_in, right_in = 4.7, 0.3
    fig_w = left_in + 1.5 * span + right_in
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(fig_w, 0.42 * n + 1.9))
    for xi in x:
        ax.axvline(xi, color=grid, lw=1, zorder=0)

    def short(r):
        return " · ".join(im.replace("DSC_", "") for im in r["images"])

    for i, r in enumerate(rs):
        color, ls = styles[i]
        ax.plot(x, ranks[i], color=color, ls=ls, lw=2, zorder=2)
        ax.plot(
            x, ranks[i], "o", ms=8, mfc="white", mec=color, mew=2, zorder=3
        )
        tag = f"T{r['triplet']:02d}"
        left = f"{ranks[i, 0]:>2d}   {tag}  ({short(r)})"
        if r["status"] != "ok":
            left += f"  [{r['status']}]"
        ax.text(-0.12, ranks[i, 0], left, ha="right", va="center",
                color=text_primary, fontsize=9)
        ax.text(x[-1] + 0.12, ranks[i, -1], f"{tag}  {ranks[i, -1]}", ha="left",
                va="center", color=text_primary, fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], color=text_primary)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_yticks([])
    ax.set_ylim(n + 0.6, 0.4)
    # Value table, one row per triplet aligned with its rank in the last column
    for (title, _), cx in zip(table, tcols):
        ax.text(cx, 0.25, title, ha="right", va="bottom", color=text_primary,
                fontsize=9, clip_on=False)
    if len(table):
        ax.plot([tx0 - tdx + 0.1, tcols[-1]], [0.35, 0.35], color=grid, lw=1,
                clip_on=False)
    for i, r in enumerate(rs):
        y = ranks[i, -1]
        if y % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, xmin=0, xmax=1, color="#f5f5f5", zorder=-1,
                       lw=0)
        for (_, val), cx in zip(table, tcols):
            ax.text(cx, y, val(r), ha="right", va="center", color=text_primary,
                    fontsize=9, family="DejaVu Sans Mono")
    ax.set_xlim(-0.15, -0.15 + span)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.subplots_adjust(left=left_in / fig_w, right=1 - right_in / fig_w, top=1 - 1.25 / fig.get_figheight(),
                        bottom=0.45 / fig.get_figheight())
    fig.text(
        0.01, 1 - 0.12 / fig.get_figheight(),
        f"Triplet ranking by metric ({EVAL_PIPELINE}, quality {EVAL_QUALITY})  -  1 = best",
        color=text_primary, fontsize=11, fontweight="bold", ha="left", va="top",
    )
    notes = []
    if _use("pose_mAA", "pose_mAA_q", "pose_mAA_t"):
        notes.append(
            "Pose mAA ties broken by mean pair error (rotation for mAA rotation, "
            "translation for mAA translation, rotation then translation for mAA)."
        )
    if _use("horn_mAA"):
        notes.append(
            "mAA Horn (IMC 2024/25 camera centres): ties broken by mean camera-centre "
            f"error; thresholds {', '.join(f'{t:g}' for t in HORN_THRESHOLDS_M)} m, "
            f"to_dec {HORN_TO_DEC}, skip {HORN_SKIP_THRESHOLDS}."
        )
    if _use("sparse3d_mAA"):
        notes.append(
            f"sparse3D mAA: ties broken by RMSE; {SPARSE3D_N_THRESHOLDS} log-spaced "
            f"thresholds {GSD / SPARSE3D_TH_BETTER:g}-{GSD * SPARSE3D_TH_WORSE:g} m "
            f"(GSD {GSD:g} m)."
        )
    if notes:
        import textwrap

        fig.text(
            0.01, 0.08 / fig.get_figheight(),
            textwrap.fill(" ".join(notes), width=int(fig_w * 17)),
            color=text_secondary, fontsize=7.5, ha="left", va="bottom",
        )
    fig.savefig(out_file, dpi=200, facecolor="white")
    fig.savefig(Path(out_file).with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    logger.info(f"Ranking plot -> {out_file}")


if __name__ == "__main__":
    if SYNTHETIC:
        # No images and no GT reconstruction: gt_poses.txt is given
        if not GT_POSES_FILE.exists():
            raise FileNotFoundError(
                f"{GT_POSES_FILE} not found: run make_synthetic_dataset.py first."
            )
        logger.info(f"SYNTHETIC dataset {DATASET_DIR.name}: using {GT_POSES_FILE}")
        if any(m_ in METRICS for m_ in SPARSE3D_METRICS):
            logger.warning("SYNTHETIC: sparse3D metrics need a GT sparse cloud, skipped")
    elif RUN_GT_RECONSTRUCTION:
        extract_features()
        build_ground_truth()
    elif GT_POSES_FILE.exists():
        logger.info(f"RUN_GT_RECONSTRUCTION=False: using existing {GT_POSES_FILE}")
    elif (OUTPUT_DIR / "reconstruction").is_dir():
        logger.info(
            f"{GT_POSES_FILE.name} not found: computing it from the existing "
            f"reconstruction in {OUTPUT_DIR}"
        )
        build_ground_truth()
    else:
        raise FileNotFoundError(
            f"No ground truth found in {GT_DIR}. "
            "Set RUN_GT_RECONSTRUCTION = True to compute it."
        )

    gt_poses = read_gt_poses(GT_POSES_FILE)
    logger.info(f"Loaded {len(gt_poses)} ground-truth poses")

    run_evaluation()
