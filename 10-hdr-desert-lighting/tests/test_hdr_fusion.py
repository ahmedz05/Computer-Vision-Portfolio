
import json

import cv2
import numpy as np
import pytest

from src.hdr_fusion import (
    align_exposures,
    analyze_exposures,
    create_exposure_preview,
    create_hdr_radiance_map,
    exposure_fusion,
    process_files,
    tone_map_hdr,
    validate_exposure_sequence,
    validate_exposure_times,
    validate_image,
)


@pytest.fixture
def exposure_bracket():
    base = np.zeros((120, 160, 3), dtype=np.uint8)

    cv2.rectangle(base, (20, 20), (140, 100), (100, 130, 160), -1)
    cv2.circle(base, (80, 60), 25, (180, 200, 220), -1)
    cv2.line(base, (10, 110), (150, 10), (60, 80, 100), 3)

    dark = np.clip(base.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)
    normal = base.copy()
    bright = np.clip(base.astype(np.float32) * 1.5, 0, 255).astype(np.uint8)

    return [dark, normal, bright]


def test_validate_image_accepts_bgr(exposure_bracket):
    validate_image(exposure_bracket[0])


def test_validate_image_rejects_non_array():
    with pytest.raises(TypeError):
        validate_image("not an image")


def test_validate_image_rejects_empty():
    with pytest.raises(ValueError):
        validate_image(np.array([]))


def test_validate_image_rejects_grayscale():
    with pytest.raises(ValueError):
        validate_image(np.zeros((50, 50), dtype=np.uint8))


def test_validate_image_rejects_invalid_channels():
    with pytest.raises(ValueError):
        validate_image(np.zeros((50, 50, 4), dtype=np.uint8))


def test_validate_image_rejects_non_uint8():
    with pytest.raises(ValueError):
        validate_image(np.zeros((50, 50, 3), dtype=np.float32))


def test_validate_exposure_sequence_returns_dimensions(exposure_bracket):
    width, height = validate_exposure_sequence(exposure_bracket)

    assert width == 160
    assert height == 120


def test_validate_exposure_sequence_requires_multiple_images():
    with pytest.raises(ValueError):
        validate_exposure_sequence(
            [np.zeros((50, 50, 3), dtype=np.uint8)]
        )


def test_validate_exposure_sequence_rejects_mismatched_shapes():
    images = [
        np.zeros((50, 50, 3), dtype=np.uint8),
        np.zeros((60, 50, 3), dtype=np.uint8),
    ]

    with pytest.raises(ValueError):
        validate_exposure_sequence(images)


def test_validate_exposure_sequence_rejects_wrong_container():
    with pytest.raises(TypeError):
        validate_exposure_sequence("images")


def test_validate_exposure_times_accepts_valid_times():
    times = validate_exposure_times(
        [1 / 1000, 1 / 250, 1 / 60],
        image_count=3,
    )

    assert len(times) == 3
    assert np.all(times > 0)


def test_validate_exposure_times_rejects_wrong_count():
    with pytest.raises(ValueError):
        validate_exposure_times([0.01, 0.02], image_count=3)


def test_validate_exposure_times_rejects_zero():
    with pytest.raises(ValueError):
        validate_exposure_times([0.01, 0, 0.03], image_count=3)


def test_validate_exposure_times_rejects_duplicates():
    with pytest.raises(ValueError):
        validate_exposure_times([0.01, 0.01, 0.03], image_count=3)


def test_validate_exposure_times_rejects_nan():
    with pytest.raises(ValueError):
        validate_exposure_times([0.01, np.nan, 0.03], image_count=3)


def test_align_exposures_preserves_count_and_dimensions(exposure_bracket):
    aligned = align_exposures(exposure_bracket)

    assert len(aligned) == len(exposure_bracket)

    for image in aligned:
        assert image.shape == exposure_bracket[0].shape
        assert image.dtype == np.uint8


def test_align_exposures_rejects_invalid_max_bits(exposure_bracket):
    with pytest.raises(ValueError):
        align_exposures(exposure_bracket, max_bits=0)


def test_exposure_fusion_returns_valid_image(exposure_bracket):
    fused = exposure_fusion(exposure_bracket)

    assert fused.shape == exposure_bracket[0].shape
    assert fused.dtype == np.uint8
    assert np.isfinite(fused).all()


def test_exposure_fusion_can_skip_alignment(exposure_bracket):
    fused = exposure_fusion(exposure_bracket, align=False)

    assert fused.shape == exposure_bracket[0].shape


def test_exposure_fusion_rejects_negative_weights(exposure_bracket):
    with pytest.raises(ValueError):
        exposure_fusion(
            exposure_bracket,
            contrast_weight=-1,
        )


def test_exposure_fusion_rejects_all_zero_weights(exposure_bracket):
    with pytest.raises(ValueError):
        exposure_fusion(
            exposure_bracket,
            contrast_weight=0,
            saturation_weight=0,
            exposure_weight=0,
        )


def test_create_hdr_radiance_map_returns_float_image(exposure_bracket):
    hdr = create_hdr_radiance_map(
        exposure_bracket,
        [1 / 1000, 1 / 250, 1 / 60],
        align=False,
    )

    assert hdr.shape == exposure_bracket[0].shape
    assert np.issubdtype(hdr.dtype, np.floating)
    assert np.isfinite(hdr).all()


def test_create_hdr_radiance_map_rejects_wrong_times(exposure_bracket):
    with pytest.raises(ValueError):
        create_hdr_radiance_map(
            exposure_bracket,
            [0.01, 0.02],
            align=False,
        )


def test_tone_map_hdr_returns_uint8(exposure_bracket):
    hdr = create_hdr_radiance_map(
        exposure_bracket,
        [1 / 1000, 1 / 250, 1 / 60],
        align=False,
    )

    mapped = tone_map_hdr(hdr)

    assert mapped.shape == hdr.shape
    assert mapped.dtype == np.uint8


def test_tone_map_hdr_rejects_integer_input():
    with pytest.raises(TypeError):
        tone_map_hdr(np.zeros((50, 50, 3), dtype=np.uint8))


def test_tone_map_hdr_rejects_invalid_gamma():
    hdr = np.ones((50, 50, 3), dtype=np.float32)

    with pytest.raises(ValueError):
        tone_map_hdr(hdr, gamma=0)


def test_tone_map_hdr_rejects_non_finite_input():
    hdr = np.ones((50, 50, 3), dtype=np.float32)
    hdr[0, 0, 0] = np.nan

    with pytest.raises(ValueError):
        tone_map_hdr(hdr)


def test_create_exposure_preview_dimensions(exposure_bracket):
    preview = create_exposure_preview(exposure_bracket)

    assert preview.shape == (120, 480, 3)


def test_create_exposure_preview_accepts_labels(exposure_bracket):
    preview = create_exposure_preview(
        exposure_bracket,
        labels=["Underexposed", "Normal", "Overexposed"],
    )

    assert preview.shape == (120, 480, 3)


def test_create_exposure_preview_rejects_wrong_label_count(exposure_bracket):
    with pytest.raises(ValueError):
        create_exposure_preview(
            exposure_bracket,
            labels=["Dark"],
        )


def test_analyze_exposures_runs_fusion_only(exposure_bracket):
    result = analyze_exposures(
        exposure_bracket,
        align=False,
    )

    assert "fused" in result
    assert "preview" in result
    assert "hdr_radiance" not in result


def test_analyze_exposures_runs_both_methods(exposure_bracket):
    result = analyze_exposures(
        exposure_bracket,
        exposure_times=[1 / 1000, 1 / 250, 1 / 60],
        align=False,
    )

    assert "fused" in result
    assert "hdr_radiance" in result
    assert "tone_mapped" in result


def test_process_files_saves_outputs(tmp_path, exposure_bracket):
    input_paths = []

    for index, image in enumerate(exposure_bracket):
        path = tmp_path / f"exposure_{index}.png"
        assert cv2.imwrite(str(path), image)
        input_paths.append(path)

    output_dir = tmp_path / "outputs"

    report = process_files(
        input_paths,
        output_dir,
        exposure_times=[1 / 1000, 1 / 250, 1 / 60],
        align=False,
    )

    assert (output_dir / "fused.png").exists()
    assert (output_dir / "preview.png").exists()
    assert (output_dir / "tone_mapped.png").exists()
    assert (output_dir / "hdr_radiance.hdr").exists()
    assert (output_dir / "report.json").exists()

    saved = json.loads(
        (output_dir / "report.json").read_text(encoding="utf-8")
    )

    assert saved["image_count"] == 3
    assert saved["hdr_radiance_generated"] is True
    assert report["hdr_radiance_generated"] is True


def test_process_files_rejects_too_few_paths(tmp_path):
    with pytest.raises(ValueError):
        process_files([tmp_path / "one.png"], tmp_path / "outputs")


def test_process_files_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        process_files(
            [tmp_path / "missing1.png", tmp_path / "missing2.png"],
            tmp_path / "outputs",
        )
