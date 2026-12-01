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
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

import deep_image_matching as dim
from deep_image_matching import logger, timer

# Paths are resolved relative to this file, so the script can be launched from anywhere
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "Datasets" / "Cyprus"
IMAGE_DIR = DATASET_DIR / "images_full_selection"

PIPELINE = "superpoint+lightglue"
STRATEGY = "bruteforce"
QUALITY = "low"
TILING = "none"

OUTPUT_DIR = ROOT / "results" / DATASET_DIR.name / f"{PIPELINE}_{STRATEGY}_{QUALITY}"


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

    reconstruction_dir = Path(reconstruction_dir)
    if (reconstruction_dir / "images.bin").exists():
        return reconstruction_dir
    candidates = [d for d in reconstruction_dir.iterdir() if (d / "images.bin").exists()]
    if not candidates:
        raise FileNotFoundError(f"No COLMAP model found in {reconstruction_dir}")
    return max(candidates, key=lambda d: pycolmap.Reconstruction(d).num_reg_images())


def triangulate_markers(
    markers_xml: Path,
    reconstruction_dir: Path,
    out_file: Path,
    min_views: int = 2,
) -> dict:
    """Triangulate the check points of markers_xml with the reconstruction's
    camera poses and intrinsics, and save them to out_file.

    Output format (one point per line, comma separated, like gt.txt):
        label,X,Y,Z,n_views,mean_reproj_err_px,max_reproj_err_px
    Coordinates are in the reconstruction reference system.
    """
    import pycolmap

    model_dir = _largest_model_dir(reconstruction_dir)
    rec = pycolmap.Reconstruction(model_dir)
    logger.info(f"Triangulating markers with model {model_dir}")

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

    markers = read_metashape_markers(markers_xml)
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
        f"Triangulated {len(results)}/{len(markers)} markers -> {out_file}"
    )
    return results


if __name__ == "__main__":
    extract_features()
    triangulate_markers(
        markers_xml=DATASET_DIR / "markers.xml",
        reconstruction_dir=OUTPUT_DIR / "reconstruction",
        out_file=OUTPUT_DIR / "triangulated_markers.txt",
    )
