
import json

import cv2
import numpy as np
import pytest

from src.isp_pipeline import (
    color_correct,
    demosaic,
    denoise_image,
    gamma_correction,
    process_file,
    run_isp_pipeline,
    sharpen_image,
    validate_bayer_image,
    validate_color_image,
    white_balance,
)


@pytest.fixture
def color_image():
    rng = np.random.default_rng(42)
    return rng.integers(
        20,
        220,
        size=(80, 100, 3),
        dtype=np.uint8,
    )


@pytest.fixture
def raw_image():
    rng = np.random.default_rng(42)
    return rng.integers(
        20,
        220,
        size=(80, 100),
        dtype=np.uint8,
    )


def test_validate_color_image_accepts_valid_image(color_image):
    assert validate_color_image(color_image) is None


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((20, 20), dtype=np.uint8),
        np.zeros((20, 20, 4), dtype=np.uint8),
        np.zeros((20, 20, 3), dtype=np.float32),
        np.array([], dtype=np.uint8),
    ],
)
def test_validate_color_image_rejects_invalid_images(image):
    with pytest.raises((TypeError, ValueError)):
        validate_color_image(image)


def test_validate_color_image_rejects_non_array():
    with pytest.raises(TypeError):
        validate_color_image("not an image")


def test_validate_bayer_image_accepts_valid_image(raw_image):
    assert validate_bayer_image(raw_image) is None


@pytest.mark.parametrize(
    "raw",
    [
        np.zeros((20, 20, 3), dtype=np.uint8),
        np.zeros((20, 20), dtype=np.float32),
        np.zeros((1, 1), dtype=np.uint8),
        np.array([], dtype=np.uint8),
    ],
)
def test_validate_bayer_image_rejects_invalid_images(raw):
    with pytest.raises(ValueError):
        validate_bayer_image(raw)


def test_demosaic_returns_bgr_image(raw_image):
    result = demosaic(raw_image, "RGGB")

    assert result.shape == (80, 100, 3)
    assert result.dtype == np.uint8


@pytest.mark.parametrize(
    "pattern",
    ["RGGB", "BGGR", "GRBG", "GBRG"],
)
def test_demosaic_supports_bayer_patterns(raw_image, pattern):
    result = demosaic(raw_image, pattern)

    assert result.shape == (80, 100, 3)


def test_demosaic_rejects_unknown_pattern(raw_image):
    with pytest.raises(ValueError):
        demosaic(raw_image, "INVALID")


def test_white_balance_preserves_dimensions(color_image):
    result = white_balance(color_image, (1.2, 1.0, 0.8))

    assert result.shape == color_image.shape
    assert result.dtype == np.uint8


def test_white_balance_identity_preserves_pixels(color_image):
    result = white_balance(color_image, (1.0, 1.0, 1.0))

    np.testing.assert_array_equal(result, color_image)


def test_white_balance_rejects_invalid_gain_count(color_image):
    with pytest.raises(ValueError):
        white_balance(color_image, (1.0, 1.0))


def test_white_balance_rejects_non_positive_gains(color_image):
    with pytest.raises(ValueError):
        white_balance(color_image, (1.0, 0.0, 1.0))


def test_white_balance_clips_values():
    image = np.full((10, 10, 3), 200, dtype=np.uint8)

    result = white_balance(image, (2.0, 2.0, 2.0))

    assert result.max() == 255


def test_denoise_preserves_dimensions(color_image):
    result = denoise_image(color_image, strength=5)

    assert result.shape == color_image.shape
    assert result.dtype == np.uint8


def test_denoise_zero_strength_returns_copy(color_image):
    result = denoise_image(
        color_image,
        strength=0,
        color_strength=0,
    )

    np.testing.assert_array_equal(result, color_image)
    assert result is not color_image


def test_denoise_rejects_negative_strength(color_image):
    with pytest.raises(ValueError):
        denoise_image(color_image, strength=-1)


def test_denoise_rejects_even_template_window(color_image):
    with pytest.raises(ValueError):
        denoise_image(color_image, template_window=6)


def test_color_correct_identity_preserves_pixels(color_image):
    result = color_correct(color_image)

    np.testing.assert_array_equal(result, color_image)


def test_color_correct_accepts_custom_matrix(color_image):
    matrix = np.eye(3, dtype=np.float32) * 0.8

    result = color_correct(color_image, matrix)

    assert result.shape == color_image.shape
    assert result.dtype == np.uint8


def test_color_correct_rejects_invalid_matrix_shape(color_image):
    with pytest.raises(ValueError):
        color_correct(color_image, np.eye(2))


def test_color_correct_rejects_non_finite_matrix(color_image):
    matrix = np.eye(3, dtype=np.float32)
    matrix[0, 0] = np.nan

    with pytest.raises(ValueError):
        color_correct(color_image, matrix)


def test_gamma_correction_preserves_dimensions(color_image):
    result = gamma_correction(color_image, gamma=2.2)

    assert result.shape == color_image.shape
    assert result.dtype == np.uint8


def test_gamma_one_preserves_pixels(color_image):
    result = gamma_correction(color_image, gamma=1.0)

    np.testing.assert_array_equal(result, color_image)


@pytest.mark.parametrize("gamma", [0, -1, float("nan"), float("inf")])
def test_gamma_correction_rejects_invalid_gamma(color_image, gamma):
    with pytest.raises(ValueError):
        gamma_correction(color_image, gamma=gamma)


def test_sharpen_preserves_dimensions(color_image):
    result = sharpen_image(color_image, amount=1.0)

    assert result.shape == color_image.shape
    assert result.dtype == np.uint8


def test_sharpen_zero_amount_returns_copy(color_image):
    result = sharpen_image(color_image, amount=0)

    np.testing.assert_array_equal(result, color_image)
    assert result is not color_image


def test_sharpen_rejects_negative_amount(color_image):
    with pytest.raises(ValueError):
        sharpen_image(color_image, amount=-1)


def test_sharpen_rejects_invalid_sigma(color_image):
    with pytest.raises(ValueError):
        sharpen_image(color_image, sigma=0)


def test_pipeline_returns_all_expected_stages(color_image):
    result = run_isp_pipeline(color_image)

    assert list(result.keys()) == [
        "input",
        "white_balanced",
        "denoised",
        "color_corrected",
        "gamma_corrected",
        "final",
    ]


def test_pipeline_stage_images_have_consistent_dimensions(color_image):
    result = run_isp_pipeline(color_image)

    for stage_image in result.values():
        assert stage_image.shape == color_image.shape
        assert stage_image.dtype == np.uint8


def test_pipeline_does_not_modify_input(color_image):
    original = color_image.copy()

    run_isp_pipeline(color_image)

    np.testing.assert_array_equal(color_image, original)


def test_pipeline_supports_bayer_input(raw_image):
    result = run_isp_pipeline(
        raw_image,
        bayer_pattern="RGGB",
    )

    assert "demosaiced" in result
    assert result["final"].shape == (80, 100, 3)


def test_pipeline_rejects_invalid_bayer_pattern(raw_image):
    with pytest.raises(ValueError):
        run_isp_pipeline(
            raw_image,
            bayer_pattern="INVALID",
        )


def test_pipeline_supports_custom_parameters(color_image):
    result = run_isp_pipeline(
        color_image,
        white_balance_gains=(1.1, 1.0, 0.9),
        denoise_strength=3,
        gamma=1.8,
        sharpen_amount=0.5,
    )

    assert result["final"].shape == color_image.shape


def test_process_file_saves_outputs(tmp_path, color_image):
    input_path = tmp_path / "input.png"
    output_dir = tmp_path / "outputs"

    assert cv2.imwrite(str(input_path), color_image)

    report = process_file(
        input_path,
        output_dir,
        gamma=2.0,
    )

    expected_files = [
        "input.png",
        "white_balanced.png",
        "denoised.png",
        "color_corrected.png",
        "gamma_corrected.png",
        "final.png",
        "report.json",
    ]

    for filename in expected_files:
        assert (output_dir / filename).is_file()

    assert report["image_dimensions"] == {
        "width": 100,
        "height": 80,
        "channels": 3,
    }


def test_process_file_report_contains_pipeline_stages(tmp_path, color_image):
    input_path = tmp_path / "input.png"
    output_dir = tmp_path / "outputs"

    cv2.imwrite(str(input_path), color_image)

    process_file(input_path, output_dir)

    report = json.loads(
        (output_dir / "report.json").read_text(encoding="utf-8")
    )

    assert "final" in report["processing_stages"]
    assert report["bayer_pattern"] is None


def test_process_file_rejects_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        process_file(
            tmp_path / "missing.png",
            tmp_path / "outputs",
        )


def test_process_file_supports_bayer_input(tmp_path, raw_image):
    input_path = tmp_path / "raw.png"
    output_dir = tmp_path / "bayer_outputs"

    assert cv2.imwrite(str(input_path), raw_image)

    report = process_file(
        input_path,
        output_dir,
        bayer_pattern="RGGB",
    )

    assert report["bayer_pattern"] == "RGGB"
    assert (output_dir / "demosaiced.png").is_file()
    assert (output_dir / "final.png").is_file()
