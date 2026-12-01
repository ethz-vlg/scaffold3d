"""Input sizes for the released Scaffold3D checkpoint, in (height, width) order."""
import os
import warnings

TRAINING_HW = frozenset((h, 512) for h in (384, 336, 288, 240, 160))
EVALUATION_HW = (384, 512)


def check_scaffold_resolution(model, height: int, width: int) -> None:
    """Check the actual predictor canvas, not the original source-image size."""
    if not getattr(model, "_is_scaffold3d_release", False):
        return
    hw = (int(height), int(width))
    if hw == EVALUATION_HW:
        return
    message = (
        f"The Scaffold3D predictor canvas is {hw[0]}x{hw[1]} (height x width). "
        "Published comparisons use 384x512 after resizing and center cropping; "
        "accuracy and method rankings at other resolutions are not established. "
    )
    if hw not in TRAINING_HW:
        message += (
            "This size is outside the configured training sizes "
            "384x512, 336x512, 288x512, 240x512, and 160x512. "
            "Use --eval_preprocess mast3r_512x384, or explicitly set "
            "SCAFFOLD3D_ALLOW_UNVALIDATED_RESOLUTION=1 for a resolution experiment."
        )
        if os.environ.get("SCAFFOLD3D_ALLOW_UNVALIDATED_RESOLUTION") != "1":
            raise ValueError(message)
    else:
        message += "This size appears in the training configuration, but is not the paper's evaluation protocol."
    warnings.warn(message, UserWarning, stacklevel=2)
