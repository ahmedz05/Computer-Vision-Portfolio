
from collections import Counter


class LineCounter:
    """Counts each tracked vehicle once when it crosses a virtual line."""

    def __init__(self, orientation="horizontal", position=0.5):
        if orientation not in {"horizontal", "vertical"}:
            raise ValueError(
                "orientation must be horizontal or vertical"
            )

        if not 0 < position < 1:
            raise ValueError("position must be between 0 and 1")

        self.orientation = orientation
        self.position = float(position)

        self.previous_side = {}
        self.counted_ids = set()

        self.counts = Counter()
        self.directions = Counter()

    def _line_coordinate(self, frame_shape):
        height, width = frame_shape[:2]

        if self.orientation == "horizontal":
            return int(height * self.position)

        return int(width * self.position)

    def update(self, tracks, frame_shape):
        line = self._line_coordinate(frame_shape)

        for track in tracks:
            coordinate = (
                track.centroid[1]
                if self.orientation == "horizontal"
                else track.centroid[0]
            )

            side = -1 if coordinate < line else 1
            previous = self.previous_side.get(track.track_id)

            if (
                previous is not None
                and previous != side
                and track.track_id not in self.counted_ids
            ):
                if self.orientation == "horizontal":
                    direction = "down" if side > previous else "up"
                else:
                    direction = "right" if side > previous else "left"

                self.counted_ids.add(track.track_id)
                self.counts[track.class_name] += 1
                self.directions[direction] += 1

            self.previous_side[track.track_id] = side

        return dict(self.counts)

    @property
    def total(self):
        return sum(self.counts.values())
