import numpy as np

from src.evaluate_museum_robustness import (
    TRANSFORMS,
    build_negative_queries,
)


def test_robustness_transformations_preserve_image_shape_and_dtype():
    image = np.random.default_rng(7).integers(
        0, 256, (240, 320, 3), dtype=np.uint8
    )

    assert len(TRANSFORMS) == 4

    for transform in TRANSFORMS.values():
        transformed = transform(image)
        assert transformed.shape == image.shape
        assert transformed.dtype == np.uint8


def test_negative_query_controls_are_four_valid_bgr_images():
    shape = (240, 320, 3)
    negatives = build_negative_queries(shape)

    assert set(negatives) == {
        "negative_random_noise",
        "negative_gradient",
        "negative_checkerboard",
        "negative_blank",
    }

    for image in negatives.values():
        assert image.shape == shape
        assert image.dtype == np.uint8


def test_negative_blank_control_has_no_visual_variation():
    blank = build_negative_queries((120, 160, 3))["negative_blank"]

    assert np.count_nonzero(blank) == 0
