import io

from PIL import Image

from streamrua.perception.ring import TargetROIChangeGate


def _png(pixel: tuple[int, int] | None = None) -> bytes:
    image = Image.new("L", (64, 64))
    if pixel is not None:
        image.putpixel(pixel, 255)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_change_at_inclusive_mask_corner() -> None:
    gate = TargetROIChangeGate()
    gate.evaluate(_png(), None, 0.0)
    changed, global_score, roi_score = gate.evaluate(_png((7, 7)), None, 0.1, rois=[(5, 5, 7, 7)])
    assert global_score < gate.global_thresh
    assert roi_score == 255 / 9
    assert changed


def test_ignore_offscreen_rois_without_expanding_single_pixel_masks() -> None:
    gate = TargetROIChangeGate()
    gate.evaluate(_png(), None, 0.0)
    changed, _, roi_score = gate.evaluate(
        _png((6, 5)), None, 0.1, rois=[(70, 5, 72, 7), (5, 5, 5, 5)]
    )
    assert roi_score == 0
    assert not changed
