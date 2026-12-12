
from pathlib import Path

import cv2
import numpy as np


def validate_image(image):
    """Validate a non-empty uint8 BGR image."""
    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a NumPy array")

    if image.size == 0:
        raise ValueError("Image cannot be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image")

    if image.dtype != np.uint8:
        raise ValueError("Image must use uint8 pixel values")

    return image


def validate_grid(grid):
    """Validate a normalized bubble-grid configuration."""
    required = {"x", "y", "width", "height", "rows", "columns"}

    if not isinstance(grid, dict) or not required.issubset(grid):
        raise ValueError("Grid must define x, y, width, height, rows and columns")

    for key in ("x", "y", "width", "height"):
        value = grid[key]
        if not isinstance(value, (int, float)):
            raise ValueError(f"Grid {key} must be numeric")

    x = grid["x"]
    y = grid["y"]
    width = grid["width"]
    height = grid["height"]

    if width <= 0 or height <= 0:
        raise ValueError("Grid width and height must be positive")

    if x < 0 or y < 0 or x + width > 1 or y + height > 1:
        raise ValueError("Grid must fit inside normalized image coordinates")

    rows = grid["rows"]
    columns = grid["columns"]

    if not isinstance(rows, int) or isinstance(rows, bool) or rows < 1:
        raise ValueError("Grid rows must be a positive integer")

    if not isinstance(columns, int) or isinstance(columns, bool) or columns < 2:
        raise ValueError("Grid columns must be an integer of at least 2")


def order_points(points):
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32)

    if points.shape != (4, 2):
        raise ValueError("Exactly four two-dimensional points are required")

    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)

    ordered = np.array([
        points[np.argmin(sums)],
        points[np.argmin(differences)],
        points[np.argmax(sums)],
        points[np.argmax(differences)],
    ], dtype=np.float32)

    if abs(cv2.contourArea(ordered)) < 1:
        raise ValueError("Corner points do not form a valid quadrilateral")

    return ordered


def rectify_sheet(image, corners, output_size=(800, 1000)):
    """Correct perspective using four supplied sheet corners."""
    validate_image(image)

    if len(output_size) != 2:
        raise ValueError("output_size must contain width and height")

    width, height = output_size

    if width < 2 or height < 2:
        raise ValueError("Output dimensions must be at least 2 pixels")

    source = order_points(corners)

    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1],
    ], dtype=np.float32)

    transform = cv2.getPerspectiveTransform(source, destination)

    return cv2.warpPerspective(image, transform, (width, height))


def prepare_binary(image, threshold=None):
    """Convert a sheet to a binary image where marked pixels are white."""
    validate_image(image)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    if threshold is None:
        _, binary = cv2.threshold(
            blurred,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )
    else:
        if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 255:
            raise ValueError("Threshold must be between 0 and 255")

        _, binary = cv2.threshold(
            blurred,
            threshold,
            255,
            cv2.THRESH_BINARY_INV,
        )

    return binary


def get_bubble_centers(image_shape, grid):
    """Calculate bubble centers from normalized grid coordinates."""
    validate_grid(grid)

    height, width = image_shape[:2]

    x_step = grid["width"] * width / grid["columns"]
    y_step = grid["height"] * height / grid["rows"]

    centers = []

    for row in range(grid["rows"]):
        row_centers = []

        for column in range(grid["columns"]):
            center_x = int(round(
                (grid["x"] + (column + 0.5) * grid["width"] / grid["columns"])
                * width
            ))

            center_y = int(round(
                (grid["y"] + (row + 0.5) * grid["height"] / grid["rows"])
                * height
            ))

            row_centers.append((center_x, center_y))

        centers.append(row_centers)

    radius = max(2, int(round(min(x_step, y_step) * 0.28)))

    return centers, radius



def measure_bubble(binary, center, radius):
    """Measure dark pixels in the central interior of a bubble."""
    if not isinstance(binary, np.ndarray) or binary.ndim != 2:
        raise ValueError("Expected a single-channel binary image")

    if radius < 2:
        raise ValueError("Bubble radius must be at least 2 pixels")

    x, y = center
    height, width = binary.shape

    x1 = max(0, x - radius)
    x2 = min(width, x + radius + 1)
    y1 = max(0, y - radius)
    y2 = min(height, y + radius + 1)

    roi = binary[y1:y2, x1:x2]

    if roi.size == 0:
        raise ValueError("Bubble region lies outside the image")

    yy, xx = np.ogrid[y1:y2, x1:x2]

    # Sample only the central area to exclude the printed bubble outline.
    interior_radius = radius * 0.45

    mask = (
        (xx - x) ** 2 + (yy - y) ** 2
        <= interior_radius ** 2
    )

    pixels = roi[mask]

    if pixels.size == 0:
        return 0.0

    return float(np.count_nonzero(pixels)) / float(pixels.size)


def detect_answers(
    image,
    grid,
    fill_threshold=0.20,
    binary_threshold=None,
):
    """Read bubble marks and identify selected, blank, and ambiguous rows."""
    validate_image(image)
    validate_grid(grid)

    if not 0 < fill_threshold <= 1:
        raise ValueError("fill_threshold must be between 0 and 1")

    binary = prepare_binary(image, binary_threshold)

    centers, radius = get_bubble_centers(image.shape, grid)

    labels = [
        chr(ord("A") + index)
        for index in range(grid["columns"])
    ]

    answers = {}
    measurements = {}

    for row_index, row_centers in enumerate(centers, start=1):
        scores = [
            measure_bubble(binary, center, radius)
            for center in row_centers
        ]

        selected_indices = [
            index
            for index, score in enumerate(scores)
            if score >= fill_threshold
        ]

        if len(selected_indices) == 0:
            answer = None
            status = "blank"
        elif len(selected_indices) > 1:
            answer = None
            status = "ambiguous"
        else:
            answer = labels[selected_indices[0]]
            status = "answered"

        answers[row_index] = answer

        measurements[row_index] = {
            "scores": dict(zip(labels, scores)),
            "selected": [labels[index] for index in selected_indices],
            "status": status,
        }

    return {
        "answers": answers,
        "measurements": measurements,
        "labels": labels,
    }


def validate_answer_key(answer_key, rows, labels):
    """Ensure the answer key contains valid row numbers and choices."""
    if not isinstance(answer_key, dict) or not answer_key:
        raise ValueError("Answer key must be a non-empty dictionary")

    for question, answer in answer_key.items():
        if not isinstance(question, int) or isinstance(question, bool):
            raise ValueError("Question numbers must be integers")

        if question < 1 or question > rows:
            raise ValueError(f"Question number out of range: {question}")

        if answer not in labels:
            raise ValueError(f"Invalid answer choice for question {question}")


def grade_answers(detected_answers, answer_key):
    """Compare detected answers against an answer key."""
    if not isinstance(detected_answers, dict):
        raise ValueError("Detected answers must be a dictionary")

    if not isinstance(answer_key, dict) or not answer_key:
        raise ValueError("Answer key must be a non-empty dictionary")

    correct = 0
    incorrect = 0
    blank = 0
    ambiguous = 0

    details = {}

    for question, correct_answer in answer_key.items():
        detected = detected_answers.get(question)

        if detected is None:
            status = "blank"
            blank += 1
        elif isinstance(detected, (list, tuple, set)):
            status = "ambiguous"
            ambiguous += 1
        elif detected == correct_answer:
            status = "correct"
            correct += 1
        else:
            status = "incorrect"
            incorrect += 1

        details[question] = {
            "detected": detected,
            "correct_answer": correct_answer,
            "status": status,
        }

    total = len(answer_key)
    score = correct

    return {
        "total_questions": total,
        "correct": correct,
        "incorrect": incorrect,
        "blank": blank,
        "ambiguous": ambiguous,
        "score": score,
        "percentage": round(score / total * 100, 2),
        "details": details,
    }


def grade_sheet(
    image,
    answer_key,
    grid,
    fill_threshold=0.20,
    binary_threshold=None,
):
    """Detect marks, grade a sheet, and return detailed results."""
    validate_image(image)
    validate_grid(grid)

    labels = [
        chr(ord("A") + index)
        for index in range(grid["columns"])
    ]

    validate_answer_key(answer_key, grid["rows"], labels)

    detection = detect_answers(
        image,
        grid,
        fill_threshold,
        binary_threshold,
    )

    grading = grade_answers(detection["answers"], answer_key)

    return {
        **grading,
        "answers": detection["answers"],
        "measurements": detection["measurements"],
    }


def annotate_sheet(image, result, grid):
    """Draw detected bubble centers and grading information."""
    validate_image(image)
    validate_grid(grid)

    if not isinstance(result, dict) or "answers" not in result:
        raise ValueError("Invalid grading result")

    annotated = image.copy()

    centers, radius = get_bubble_centers(image.shape, grid)

    details = result.get("details", {})

    for question, row_centers in enumerate(centers, start=1):
        answer = result["answers"].get(question)
        detail = details.get(question, {})

        status = detail.get("status", "blank")

        if status == "correct":
            color = (0, 180, 0)
        elif status == "incorrect":
            color = (0, 0, 255)
        elif status == "ambiguous":
            color = (0, 165, 255)
        else:
            color = (180, 180, 180)

        for column, center in enumerate(row_centers):
            cv2.circle(annotated, center, radius, color, 1)

            if answer is not None:
                label = chr(ord("A") + column)

                if label == answer:
                    cv2.circle(annotated, center, max(2, radius // 2), color, -1)

        cv2.putText(
            annotated,
            str(question),
            (max(2, row_centers[0][0] - radius - 25), row_centers[0][1] + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )

    summary = (
        f"Score: {result['score']}/{result['total_questions']} "
        f"({result['percentage']:.2f}%)"
    )

    cv2.putText(
        annotated,
        summary,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2,
        cv2.LINE_AA,
    )

    return annotated


def process_file(
    image_path,
    output_path,
    answer_key,
    grid,
    fill_threshold=0.20,
    binary_threshold=None,
):
    """Load, grade, annotate, and save an answer sheet."""
    image_path = Path(image_path)
    output_path = Path(output_path)

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    result = grade_sheet(
        image,
        answer_key,
        grid,
        fill_threshold,
        binary_threshold,
    )

    annotated = annotate_sheet(image, result, grid)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(output_path), annotated):
        raise OSError(f"Could not save annotated sheet: {output_path}")

    result["output_path"] = output_path

    return result



def detect_answers_from_template(
    image,
    template_geometry,
    frame_width_px,
    frame_height_px,
    margin_px=0,
    scale_px_per_mm=5.0,
    fill_threshold=0.20,
    binary_threshold=None,
):
    """Read a form using explicit normalized bubble centres from a template.

    This supports multi-column layouts without pretending they are one
    rectangular row/column grid. The caller supplies an already rectified BGR
    image and the template's fiducial-frame dimensions.
    """
    validate_image(image)
    if not isinstance(template_geometry, dict):
        raise ValueError("template_geometry must be a dictionary")
    if not isinstance(frame_width_px, (int, float)) or frame_width_px <= 0:
        raise ValueError("frame_width_px must be positive")
    if not isinstance(frame_height_px, (int, float)) or frame_height_px <= 0:
        raise ValueError("frame_height_px must be positive")
    if not isinstance(margin_px, (int, float)) or margin_px < 0:
        raise ValueError("margin_px must be non-negative")
    if not isinstance(scale_px_per_mm, (int, float)) or scale_px_per_mm <= 0:
        raise ValueError("scale_px_per_mm must be positive")
    if not 0 < fill_threshold <= 1:
        raise ValueError("fill_threshold must be between 0 and 1")

    questions = template_geometry.get("bubbles")
    options = template_geometry.get("options")
    question_count = template_geometry.get("n_questions")
    bubble_diameter_mm = template_geometry.get("bubble_d_mm")
    if not isinstance(questions, dict) or not isinstance(options, list):
        raise ValueError("Template must define bubbles and options")
    if not isinstance(question_count, int) or question_count < 1:
        raise ValueError("Template n_questions must be a positive integer")
    if not isinstance(bubble_diameter_mm, (int, float)) or bubble_diameter_mm <= 0:
        raise ValueError("Template bubble_d_mm must be positive")

    binary = prepare_binary(image, binary_threshold)
    radius = max(2, int(round(bubble_diameter_mm * scale_px_per_mm / 2)))
    answers = {}
    measurements = {}

    for question_index in range(1, question_count + 1):
        question_key = f"q{question_index}"
        if question_key not in questions:
            raise ValueError(f"Template is missing {question_key}")
        scores = {}
        for option in options:
            if option not in questions[question_key]:
                raise ValueError(f"Template is missing {question_key}/{option}")
            u, v = questions[question_key][option]
            center = (
                int(round(margin_px + float(u) * frame_width_px)),
                int(round(margin_px + float(v) * frame_height_px)),
            )
            scores[option] = measure_bubble(binary, center, radius)

        selected = [
            option for option in options
            if scores[option] >= fill_threshold
        ]
        if not selected:
            answer = None
            status = "blank"
        elif len(selected) > 1:
            answer = selected
            status = "ambiguous"
        else:
            answer = selected[0]
            status = "answered"

        answers[question_index] = answer
        measurements[question_index] = {
            "scores": scores,
            "selected": selected,
            "status": status,
        }

    return {
        "answers": answers,
        "measurements": measurements,
        "labels": list(options),
        "bubble_radius_px": radius,
    }
