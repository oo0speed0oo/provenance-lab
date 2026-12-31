"""Runtime knobs. Set PLAB_POWER=1 on your own machine to push the limits; defaults suit a shared server."""
import os


def _int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def power() -> bool:
    return os.environ.get("PLAB_POWER", "").lower() in ("1", "true", "yes", "on")


def frames() -> int:            # video frames sampled for analysis
    return _int("PLAB_FRAMES", 96 if power() else 24)


def frame_max_side() -> int:    # sampled frames are shrunk to at most this many pixels on the long side
    return _int("PLAB_FRAME_SIDE", 1080 if power() else 720)


def crop_limit() -> int:        # images bigger than this are analysed as a centre crop
    return _int("PLAB_CROP_LIMIT", 4096 if power() else 1600)


def crop_size() -> int:
    return _int("PLAB_CROP_SIZE", 3072 if power() else 1280)


def detector_frames() -> int:   # max frames each detector sees per video
    return _int("PLAB_DET_FRAMES", 48 if power() else 12)


def max_image_mb() -> int:
    return _int("PLAB_MAX_IMAGE_MB", 500 if power() else 50)


def max_video_mb() -> int:
    return _int("PLAB_MAX_VIDEO_MB", 4096 if power() else 200)


def flow_pairs() -> int:        # consecutive-frame pairs for the optical-flow check
    return _int("PLAB_FLOW_PAIRS", 48 if power() else 16)
