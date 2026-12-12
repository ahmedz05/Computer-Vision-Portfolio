
from dataclasses import dataclass
from math import hypot


@dataclass
class Track:
    track_id: int
    centroid: tuple[int, int]
    bbox: tuple[int, int, int, int]
    class_name: str
    confidence: float
    missed: int = 0


class CentroidTracker:
    """Greedy centroid tracker with short missed-detection tolerance."""

    def __init__(self, max_distance=70, max_missed=8):
        if max_distance <= 0 or max_missed < 0:
            raise ValueError("Invalid tracker configuration")

        self.max_distance = float(max_distance)
        self.max_missed = int(max_missed)

        self.next_id = 1
        self.tracks = {}

    @staticmethod
    def _center(bbox):
        x, y, w, h = bbox
        return (
            int(x + w / 2),
            int(y + h / 2),
        )

    def update(self, detections):
        detections = list(detections)

        unmatched = set(self.tracks)
        assignments = []
        candidates = []

        for detection_index, detection in enumerate(detections):
            center = self._center(detection.bbox)

            for track_id, track in self.tracks.items():
                distance = hypot(
                    center[0] - track.centroid[0],
                    center[1] - track.centroid[1],
                )

                if distance <= self.max_distance:
                    candidates.append(
                        (distance, track_id, detection_index)
                    )

        used_detections = set()

        for _, track_id, detection_index in sorted(candidates):
            if (
                track_id not in unmatched
                or detection_index in used_detections
            ):
                continue

            unmatched.remove(track_id)
            used_detections.add(detection_index)

            assignments.append(
                (track_id, detection_index)
            )

        updated = {}

        for track_id, detection_index in assignments:
            detection = detections[detection_index]

            updated[track_id] = Track(
                track_id,
                self._center(detection.bbox),
                detection.bbox,
                detection.class_name,
                detection.confidence,
                0,
            )

        for track_id in unmatched:
            old_track = self.tracks[track_id]
            old_track.missed += 1

            if old_track.missed <= self.max_missed:
                updated[track_id] = old_track

        for detection_index, detection in enumerate(detections):
            if detection_index in used_detections:
                continue

            track_id = self.next_id
            self.next_id += 1

            updated[track_id] = Track(
                track_id,
                self._center(detection.bbox),
                detection.bbox,
                detection.class_name,
                detection.confidence,
                0,
            )

        self.tracks = updated

        return list(self.tracks.values())
