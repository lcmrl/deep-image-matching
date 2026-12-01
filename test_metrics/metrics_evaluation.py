"""
Extract and match local features with deep-image-matching (used as a Python module)
on the test datasets used for metrics evaluation.

Currently configured for:
    dataset:  ./test_metrics/Datasets/Cyprus
    pipeline: superpoint+lightglue
"""

from pathlib import Path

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


if __name__ == "__main__":
    extract_features()
