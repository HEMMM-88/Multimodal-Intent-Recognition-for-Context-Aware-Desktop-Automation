"""
mouth_detector.py
Detects whether a thumb-index finger pinch is held close to the user's mouth.

Uses MediaPipe FaceMesh mouth landmarks with short-term caching so tracking
stays stable even when the user's hand briefly covers the mouth while speaking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# MediaPipe FaceMesh landmark indices for the mouth region.
_UPPER_LIP = 13
_LOWER_LIP = 14
_MOUTH_LEFT = 61
_MOUTH_RIGHT = 291


def _dist2d(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x1 - x2, y1 - y2)


@dataclass(frozen=True)
class MouthRegion:
    """Normalized mouth center and width in image coordinates (0-1)."""
    center_x: float
    center_y: float
    width: float
    timestamp: float


def compute_mouth_region(face_landmarks, timestamp: float) -> MouthRegion | None:
    """Extract normalized mouth center and width from FaceMesh landmarks."""
    try:
        upper = face_landmarks[_UPPER_LIP]
        lower = face_landmarks[_LOWER_LIP]
        left = face_landmarks[_MOUTH_LEFT]
        right = face_landmarks[_MOUTH_RIGHT]
    except (IndexError, TypeError):
        return None

    center_x = (upper.x + lower.x + left.x + right.x) / 4.0
    center_y = (upper.y + lower.y + left.y + right.y) / 4.0
    width = _dist2d(left.x, left.y, right.x, right.y)
    if width <= 1e-4:
        return None
    return MouthRegion(
        center_x=center_x,
        center_y=center_y,
        width=width,
        timestamp=timestamp,
    )


def evaluate_mouth_pinch(
    hand_landmarks,
    mouth: MouthRegion | None,
    pinch_ratio: float = 0.50,
    proximity_ratio: float = 2.2,
) -> tuple[bool, float, tuple[float, float] | None]:
    """
    Check if thumb tip (4) and index tip (8) are pinched near the mouth.

    Uses raw landmark geometry instead of the discrete gesture label so it
    works even when the index finger stays partially upright (which the
    single-hand classifier labels as ``pointing_up``).

    Returns
    -------
    (is_mouth_pinch, normalized_distance, pinch_midpoint_xy)
        ``normalized_distance`` is distance to mouth center divided by mouth width
        (``float('inf')`` if no mouth region is available).
    """
    if hand_landmarks is None or mouth is None:
        return False, float("inf"), None

    thumb = hand_landmarks[4]
    index = hand_landmarks[8]
    mcp_index = hand_landmarks[5]
    mcp_pinky = hand_landmarks[17]

    palm_span = _dist2d(mcp_index.x, mcp_index.y, mcp_pinky.x, mcp_pinky.y)
    pinch_dist = _dist2d(thumb.x, thumb.y, index.x, index.y)
    pinch_threshold = max(0.015, palm_span * pinch_ratio)
    is_pinched = pinch_dist <= pinch_threshold

    mid_x = (thumb.x + index.x) * 0.5
    mid_y = (thumb.y + index.y) * 0.5
    mouth_dist = _dist2d(mid_x, mid_y, mouth.center_x, mouth.center_y)
    norm_dist = mouth_dist / max(mouth.width, 0.02)

    near_mouth = norm_dist <= proximity_ratio
    return (is_pinched and near_mouth), norm_dist, (mid_x, mid_y)


class MouthTracker:
    """
    Caches the most recently observed mouth region so mouth-pinch detection
    does not drop out the moment the user's hand moves in front of their lips.
    """

    def __init__(
        self,
        cache_seconds: float = 2.0,
        detect_every_n_frames: int = 2,
        pinch_ratio: float = 0.50,
        proximity_ratio: float = 2.2,
    ):
        self.cache_seconds = cache_seconds
        self.detect_every_n_frames = max(1, detect_every_n_frames)
        self.pinch_ratio = pinch_ratio
        self.proximity_ratio = proximity_ratio
        self._last_mouth: MouthRegion | None = None
        self._frame_count = 0

    def should_run_face_mesh(self) -> bool:
        """Throttle FaceMesh calls to protect FPS while keeping cache fresh."""
        self._frame_count += 1
        if self._last_mouth is None:
            return True
        return (self._frame_count % self.detect_every_n_frames) == 0

    def update_from_landmarks(self, face_landmarks, now: float) -> MouthRegion | None:
        """Update cached mouth region when FaceMesh finds a face."""
        if face_landmarks is not None:
            region = compute_mouth_region(face_landmarks, now)
            if region is not None:
                self._last_mouth = region
                return region
        return self.get_mouth(now)

    def get_mouth(self, now: float) -> MouthRegion | None:
        """Return cached mouth region if still within ``cache_seconds``."""
        if self._last_mouth is None:
            return None
        if (now - self._last_mouth.timestamp) > self.cache_seconds:
            self._last_mouth = None
            return None
        return self._last_mouth

    def check_hands(
        self,
        hand_landmarks_list: list,
        now: float,
    ) -> tuple[bool, float, tuple[float, float] | None, MouthRegion | None]:
        """Return whether any visible hand is pinching near the mouth."""
        mouth = self.get_mouth(now)
        if mouth is None or not hand_landmarks_list:
            return False, float("inf"), None, mouth

        best_dist = float("inf")
        best_mid = None
        for lm in hand_landmarks_list:
            matched, dist, mid = evaluate_mouth_pinch(
                lm,
                mouth,
                pinch_ratio=self.pinch_ratio,
                proximity_ratio=self.proximity_ratio,
            )
            if matched:
                return True, dist, mid, mouth
            if dist < best_dist:
                best_dist = dist
                best_mid = mid

        return False, best_dist, best_mid, mouth
