
import json

import cv2
import numpy as np
import pytest

from src.exhibit_recognition import (
    create_detector,
    create_matcher,
    draw_exhibit_overlay,
    estimate_homography,
    extract_features,
    load_image,
    match_descriptors,
    process_file,
    process_query,
    project_exhibit_boundary,
    recognize_exhibit,
    register_exhibit,
    save_report,
    validate_exhibit_metadata,
    validate_image,
)
from src.exhibit_database import ExhibitDatabase


@pytest.fixture
def textured_image():
    """Create a deterministic image with plenty of visual features."""
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (360, 480, 3), dtype=np.uint8)

    for index in range(18):
        x = int(rng.integers(20, 440))
        y = int(rng.integers(20, 320))
        color = tuple(int(v) for v in rng.integers(0, 256, 3))
        cv2.circle(image, (x, y), 8 + index % 15, color, 2)

    cv2.putText(
        image,
        "MUSEUM EXHIBIT 2026",
        (35, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
    )

    return image


@pytest.fixture
def metadata():
    return {
        "id": "exhibit-001",
        "name": "Ancient Egyptian Sculpture",
        "description": "A historical sculpture exhibit.",
        "location": "Museum Hall A",
    }


@pytest.fixture
def registered_exhibit(textured_image, metadata):
    return register_exhibit(textured_image, metadata)


# ---------------------------------------------------------
# Image validation
# ---------------------------------------------------------

def test_validate_image_accepts_valid_bgr_image(textured_image):
    validate_image(textured_image)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((20, 20), dtype=np.uint8),
        np.zeros((20, 20, 4), dtype=np.uint8),
        np.zeros((20, 20, 3), dtype=np.float32),
        np.zeros((0, 20, 3), dtype=np.uint8),
    ],
)
def test_validate_image_rejects_invalid_images(image):
    with pytest.raises(ValueError):
        validate_image(image)


def test_validate_image_rejects_non_array():
    with pytest.raises(TypeError):
        validate_image("not an image")


# ---------------------------------------------------------
# Metadata validation
# ---------------------------------------------------------

def test_validate_metadata_accepts_valid_metadata(metadata):
    validate_exhibit_metadata(metadata)


@pytest.mark.parametrize(
    "field",
    ["id", "name", "description", "location"],
)
def test_validate_metadata_rejects_missing_fields(metadata, field):
    invalid = metadata.copy()
    del invalid[field]

    with pytest.raises(ValueError):
        validate_exhibit_metadata(invalid)


@pytest.mark.parametrize("value", ["", "   ", None, 123])
def test_validate_metadata_rejects_invalid_name(metadata, value):
    invalid = metadata.copy()
    invalid["name"] = value

    with pytest.raises(ValueError):
        validate_exhibit_metadata(invalid)


def test_validate_metadata_rejects_non_dictionary():
    with pytest.raises(TypeError):
        validate_exhibit_metadata("invalid")


# ---------------------------------------------------------
# ORB feature extraction
# ---------------------------------------------------------

def test_create_detector_returns_orb_detector():
    detector = create_detector()
    assert detector is not None


@pytest.mark.parametrize("nfeatures", [0, -1, 1.5, True])
def test_create_detector_rejects_invalid_feature_count(nfeatures):
    with pytest.raises(ValueError):
        create_detector(nfeatures)


def test_extract_features_returns_keypoints_and_descriptors(textured_image):
    keypoints, descriptors = extract_features(textured_image)

    assert len(keypoints) > 0
    assert descriptors is not None
    assert descriptors.dtype == np.uint8
    assert descriptors.shape[1] == 32


def test_extract_features_accepts_custom_detector(textured_image):
    detector = create_detector(500)
    keypoints, descriptors = extract_features(textured_image, detector)

    assert len(keypoints) > 0
    assert descriptors is not None


def test_extract_features_rejects_invalid_image():
    with pytest.raises(ValueError):
        extract_features(np.zeros((10, 10), dtype=np.uint8))


# ---------------------------------------------------------
# Exhibit registration
# ---------------------------------------------------------

def test_register_exhibit_returns_complete_record(textured_image, metadata):
    exhibit = register_exhibit(textured_image, metadata)

    assert exhibit["metadata"]["id"] == metadata["id"]
    assert exhibit["descriptors"] is not None
    assert len(exhibit["keypoints"]) >= 4
    assert exhibit["image_shape"] == textured_image.shape
    assert np.array_equal(exhibit["image"], textured_image)


def test_register_exhibit_copies_metadata(textured_image, metadata):
    exhibit = register_exhibit(textured_image, metadata)
    metadata["name"] = "Changed"

    assert exhibit["metadata"]["name"] == "Ancient Egyptian Sculpture"


def test_register_exhibit_rejects_blank_image(metadata):
    image = np.zeros((200, 200, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        register_exhibit(image, metadata)


def test_register_exhibit_rejects_invalid_metadata(textured_image):
    with pytest.raises(ValueError):
        register_exhibit(textured_image, {})


# ---------------------------------------------------------
# Descriptor matching
# ---------------------------------------------------------

def test_create_matcher_uses_hamming_distance():
    matcher = create_matcher()
    assert matcher is not None


def test_match_descriptors_finds_matches(registered_exhibit):
    descriptors = registered_exhibit["descriptors"]

    matches = match_descriptors(descriptors, descriptors)

    assert len(matches) >= 4


def test_match_descriptors_returns_empty_for_empty_input():
    query = np.empty((0, 32), dtype=np.uint8)
    reference = np.empty((0, 32), dtype=np.uint8)

    assert match_descriptors(query, reference) == []


@pytest.mark.parametrize("ratio", [0.0, 1.0, -0.1, 1.1])
def test_match_descriptors_rejects_invalid_ratio(ratio, registered_exhibit):
    descriptors = registered_exhibit["descriptors"]

    with pytest.raises(ValueError):
        match_descriptors(descriptors, descriptors, ratio)


def test_match_descriptors_rejects_wrong_descriptor_shape():
    query = np.zeros((10, 16), dtype=np.uint8)
    reference = np.zeros((10, 16), dtype=np.uint8)

    with pytest.raises(ValueError):
        match_descriptors(query, reference)


def test_match_descriptors_rejects_wrong_dtype():
    query = np.zeros((10, 32), dtype=np.float32)
    reference = np.zeros((10, 32), dtype=np.float32)

    with pytest.raises(ValueError):
        match_descriptors(query, reference)


# ---------------------------------------------------------
# Homography and projection
# ---------------------------------------------------------

def test_estimate_homography_recovers_translation():
    source_points = [(10, 10), (100, 10), (100, 100), (10, 100)]
    destination_points = [(20, 30), (110, 30), (110, 120), (20, 120)]

    source = [cv2.KeyPoint(float(x), float(y), 1) for x, y in source_points]
    destination = [
        cv2.KeyPoint(float(x), float(y), 1)
        for x, y in destination_points
    ]

    matches = [
        cv2.DMatch(index, index, 0.0)
        for index in range(4)
    ]

    homography, mask = estimate_homography(source, destination, matches)

    assert homography is not None
    assert mask is not None
    assert int(mask.sum()) == 4


def test_estimate_homography_rejects_too_few_matches():
    points = [cv2.KeyPoint(10.0, 10.0, 1)]
    matches = [cv2.DMatch(0, 0, 0.0)]

    homography, mask = estimate_homography(points, points, matches)

    assert homography is None
    assert mask is None


def test_estimate_homography_rejects_invalid_threshold():
    with pytest.raises(ValueError):
        estimate_homography([], [], [], 0)


def test_project_exhibit_boundary_returns_four_corners(textured_image):
    homography = np.eye(3, dtype=np.float64)

    polygon = project_exhibit_boundary(
        textured_image,
        textured_image.shape,
        homography,
    )

    assert polygon.shape == (4, 1, 2)
    assert np.isfinite(polygon).all()


def test_project_exhibit_boundary_rejects_invalid_homography(textured_image):
    with pytest.raises(ValueError):
        project_exhibit_boundary(
            textured_image,
            textured_image.shape,
            np.eye(2),
        )


def test_project_exhibit_boundary_rejects_invalid_dimensions(textured_image):
    with pytest.raises(ValueError):
        project_exhibit_boundary(
            textured_image,
            (0, 0, 3),
            np.eye(3),
        )


# ---------------------------------------------------------
# Overlay rendering
# ---------------------------------------------------------

def test_draw_overlay_returns_new_image(textured_image, metadata):
    polygon = np.array(
        [[[20, 20]], [[300, 20]], [[300, 300]], [[20, 300]]],
        dtype=np.float32,
    )

    output = draw_exhibit_overlay(textured_image, polygon, metadata)

    assert output.shape == textured_image.shape
    assert output.dtype == np.uint8
    assert not np.shares_memory(output, textured_image)


def test_draw_overlay_does_not_modify_original(textured_image, metadata):
    original = textured_image.copy()
    polygon = np.array(
        [[[20, 20]], [[300, 20]], [[300, 300]], [[20, 300]]],
        dtype=np.float32,
    )

    draw_exhibit_overlay(textured_image, polygon, metadata)

    assert np.array_equal(textured_image, original)


def test_draw_overlay_rejects_invalid_polygon(textured_image, metadata):
    with pytest.raises(ValueError):
        draw_exhibit_overlay(
            textured_image,
            np.zeros((3, 1, 2), dtype=np.float32),
            metadata,
        )


# ---------------------------------------------------------
# Recognition
# ---------------------------------------------------------

def test_recognize_exhibit_matches_registered_image(
    textured_image,
    registered_exhibit,
):
    result = recognize_exhibit(textured_image, [registered_exhibit])

    assert result["recognized"] is True
    assert result["exhibit"]["id"] == "exhibit-001"
    assert result["good_matches"] >= 12
    assert result["inliers"] >= 8


def test_recognize_exhibit_rejects_empty_database(textured_image):
    result = recognize_exhibit(textured_image, [])

    assert result["recognized"] is False
    assert result["exhibit"] is None


def test_recognize_exhibit_rejects_featureless_query(registered_exhibit):
    blank = np.zeros((360, 480, 3), dtype=np.uint8)

    result = recognize_exhibit(blank, [registered_exhibit])

    assert result["recognized"] is False
    assert result["exhibit"] is None


def test_recognize_exhibit_rejects_invalid_minimum_matches(
    textured_image,
    registered_exhibit,
):
    with pytest.raises(ValueError):
        recognize_exhibit(
            textured_image,
            [registered_exhibit],
            min_matches=3,
        )


def test_recognize_exhibit_rejects_invalid_inlier_ratio(
    textured_image,
    registered_exhibit,
):
    with pytest.raises(ValueError):
        recognize_exhibit(
            textured_image,
            [registered_exhibit],
            min_inlier_ratio=1.5,
        )


def test_process_query_returns_annotated_image(
    textured_image,
    registered_exhibit,
):
    output, report = process_query(
        textured_image,
        [registered_exhibit],
    )

    assert output.shape == textured_image.shape
    assert report["recognized"] is True
    assert report["exhibit"]["id"] == "exhibit-001"


# ---------------------------------------------------------
# File operations
# ---------------------------------------------------------

def test_load_image_reads_saved_image(tmp_path, textured_image):
    image_path = tmp_path / "reference.png"
    assert cv2.imwrite(str(image_path), textured_image)

    loaded = load_image(image_path)

    assert loaded.shape == textured_image.shape


def test_load_image_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")


def test_load_image_rejects_unreadable_file(tmp_path):
    image_path = tmp_path / "invalid.png"
    image_path.write_text("not an image", encoding="utf-8")

    with pytest.raises(ValueError):
        load_image(image_path)


def test_save_report_creates_json_file(tmp_path):
    report = {"recognized": True, "inliers": 20}
    report_path = tmp_path / "reports" / "result.json"

    save_report(report, report_path)

    with report_path.open(encoding="utf-8") as file:
        loaded = json.load(file)

    assert loaded == report


def test_process_file_saves_output_and_report(
    tmp_path,
    textured_image,
    registered_exhibit,
):
    input_path = tmp_path / "query.png"
    output_path = tmp_path / "outputs" / "annotated.png"
    report_path = tmp_path / "reports" / "report.json"

    assert cv2.imwrite(str(input_path), textured_image)

    report = process_file(
        input_path,
        [registered_exhibit],
        output_path,
        report_path,
    )

    assert output_path.is_file()
    assert report_path.is_file()
    assert report["recognized"] is True


# ---------------------------------------------------------
# Exhibit database
# ---------------------------------------------------------

def test_database_starts_empty():
    database = ExhibitDatabase()

    assert len(database) == 0
    assert database.list_exhibits() == []


def test_database_adds_exhibit(textured_image, metadata):
    database = ExhibitDatabase()

    record = database.add(textured_image, metadata)

    assert len(database) == 1
    assert record["metadata"]["id"] in database


def test_database_rejects_duplicate_id(textured_image, metadata):
    database = ExhibitDatabase()
    database.add(textured_image, metadata)

    with pytest.raises(ValueError):
        database.add(textured_image, metadata)


def test_database_get_returns_exhibit(textured_image, metadata):
    database = ExhibitDatabase()
    database.add(textured_image, metadata)

    record = database.get("exhibit-001")

    assert record is not None
    assert record["metadata"]["name"] == metadata["name"]


def test_database_get_returns_none_for_unknown_id():
    database = ExhibitDatabase()

    assert database.get("missing") is None


def test_database_remove_existing_exhibit(textured_image, metadata):
    database = ExhibitDatabase()
    database.add(textured_image, metadata)

    assert database.remove("exhibit-001") is True
    assert len(database) == 0


def test_database_remove_unknown_exhibit():
    database = ExhibitDatabase()

    assert database.remove("missing") is False


def test_database_list_returns_metadata(textured_image, metadata):
    database = ExhibitDatabase()
    database.add(textured_image, metadata)

    exhibits = database.list_exhibits()

    assert len(exhibits) == 1
    assert exhibits[0]["id"] == metadata["id"]


def test_database_recognizes_registered_exhibit(textured_image, metadata):
    database = ExhibitDatabase()
    database.add(textured_image, metadata)

    result = database.recognize(textured_image)

    assert result["recognized"] is True
    assert result["exhibit"]["id"] == metadata["id"]


def test_database_save_and_load_round_trip(
    tmp_path,
    textured_image,
    metadata,
):
    database = ExhibitDatabase()
    database.add(textured_image, metadata)

    catalog_path = tmp_path / "catalog" / "exhibits.json"
    image_directory = tmp_path / "catalog" / "images"

    database.save(catalog_path, image_directory)

    loaded = ExhibitDatabase.load(catalog_path, image_directory)

    assert len(loaded) == 1
    assert loaded.get(metadata["id"]) is not None

    result = loaded.recognize(textured_image)
    assert result["recognized"] is True


def test_database_load_rejects_missing_catalog(tmp_path):
    with pytest.raises(FileNotFoundError):
        ExhibitDatabase.load(tmp_path / "missing.json")


def test_database_load_rejects_unsupported_version(tmp_path):
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps({"version": 999, "exhibits": []}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        ExhibitDatabase.load(catalog_path)


def test_database_load_rejects_invalid_catalog_structure(tmp_path):
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps({"version": 1, "exhibits": "invalid"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        ExhibitDatabase.load(catalog_path)


def test_database_load_rejects_missing_reference_image(tmp_path):
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps({
            "version": 1,
            "exhibits": [{
                "metadata": {
                    "id": "missing-image",
                    "name": "Missing",
                    "description": "Missing image test",
                    "location": "Hall",
                },
                "image": "missing.png",
            }],
        }),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError):
        ExhibitDatabase.load(catalog_path)
