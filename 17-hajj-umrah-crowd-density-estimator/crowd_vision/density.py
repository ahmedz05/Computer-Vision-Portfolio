
import cv2
import numpy as np


CONGESTION_LEVELS = {
    "low": (0.0, 0.15),
    "moderate": (0.15, 0.35),
    "high": (0.35, 0.60),
    "critical": (0.60, 1.01),
}


class CrowdDensityAnalyzer:
    """Estimates spatial crowd density from detected person locations."""

    def __init__(self, rows=4, columns=4):
        if rows <= 0 or columns <= 0:
            raise ValueError("Grid dimensions must be positive")

        self.rows = int(rows)
        self.columns = int(columns)

    def analyze(self, detections, frame_shape):
        height, width = frame_shape[:2]

        if height <= 0 or width <= 0:
            raise ValueError("Invalid frame dimensions")

        grid = np.zeros(
            (self.rows, self.columns),
            dtype=np.int32,
        )

        for detection in detections:
            x, y, box_width, box_height = detection.bbox

            # Use the bottom-center point as an approximate
            # ground-contact location for each person.
            center_x = x + box_width // 2
            foot_y = y + box_height

            column = min(
                self.columns - 1,
                max(0, int(center_x * self.columns / width)),
            )

            row = min(
                self.rows - 1,
                max(0, int(foot_y * self.rows / height)),
            )

            grid[row, column] += 1

        # Normalize each cell by its image area.
        cell_area = (
            (height / self.rows)
            * (width / self.columns)
        )

        density = grid.astype(np.float32) / cell_area

        return {
            "grid_counts": grid,
            "density_map": density,
            "total_people": len(detections),
            "busiest_cell": (
                tuple(map(int, np.unravel_index(
                    np.argmax(grid), grid.shape
                )))
                if detections else None
            ),
        }

    @staticmethod
    def classify_congestion(occupancy_ratio):
        if not 0 <= occupancy_ratio <= 1:
            raise ValueError(
                "occupancy_ratio must be between 0 and 1"
            )

        if occupancy_ratio < 0.15:
            return "low"
        if occupancy_ratio < 0.35:
            return "moderate"
        if occupancy_ratio < 0.60:
            return "high"

        return "critical"

    def create_heatmap(self, analysis, frame_shape):
        height, width = frame_shape[:2]

        grid = analysis["grid_counts"].astype(np.float32)

        if grid.max() > 0:
            normalized = cv2.normalize(
                grid,
                None,
                0,
                255,
                cv2.NORM_MINMAX,
            )
        else:
            normalized = np.zeros_like(grid)

        enlarged = cv2.resize(
            normalized,
            (width, height),
            interpolation=cv2.INTER_CUBIC,
        )

        enlarged = np.clip(
            enlarged, 0, 255
        ).astype(np.uint8)

        return cv2.applyColorMap(
            enlarged,
            cv2.COLORMAP_JET,
        )
