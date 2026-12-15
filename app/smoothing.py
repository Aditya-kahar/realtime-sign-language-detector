from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field


@dataclass
class SmoothingResult:
    raw_label: str
    raw_confidence: float
    smoothed_label: str | None
    smoothed_confidence: float
    committed_letter: str | None
    dwell_progress: float


@dataclass
class PredictionSmoother:
    """Stabilizes frame-by-frame CNN predictions and commits steady letters."""

    window_size: int = 8
    confidence_threshold: float = 0.75
    dwell_frames: int = 8
    _history: deque[tuple[str, float]] = field(init=False)
    _current_hold_label: str | None = field(default=None, init=False)
    _hold_count: int = field(default=0, init=False)
    _committed_for_current_hold: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self._history = deque(maxlen=self.window_size)

    def configure(
        self,
        *,
        confidence_threshold: float | None = None,
        dwell_frames: int | None = None,
        window_size: int | None = None,
    ) -> None:
        if confidence_threshold is not None:
            self.confidence_threshold = max(0.1, min(0.99, float(confidence_threshold)))
        if dwell_frames is not None:
            self.dwell_frames = max(2, min(30, int(dwell_frames)))
        if window_size is not None:
            new_size = max(3, min(20, int(window_size)))
            if new_size != self.window_size:
                self.window_size = new_size
                self._history = deque(self._history, maxlen=new_size)

    def reset_hand(self) -> None:
        """Reset state when hand leaves the frame so the same letter can be signed again."""
        self._history.clear()
        self._current_hold_label = None
        self._hold_count = 0
        self._committed_for_current_hold = False

    def update(self, label: str, confidence: float) -> SmoothingResult:
        if confidence >= self.confidence_threshold:
            self._history.append((label, confidence))
        else:
            # Weak predictions decay hold stability instead of poisoning the vote
            self._hold_count = max(0, self._hold_count - 1)
            if self._hold_count == 0:
                self._current_hold_label = None
                self._committed_for_current_hold = False

        if not self._history:
            return SmoothingResult(
                raw_label=label,
                raw_confidence=confidence,
                smoothed_label=None,
                smoothed_confidence=0.0,
                committed_letter=None,
                dwell_progress=0.0,
            )

        counts = Counter(item[0] for item in self._history)
        smoothed_label, top_count = counts.most_common(1)[0]
        matching_confs = [conf for lbl, conf in self._history if lbl == smoothed_label]
        smoothed_conf = sum(matching_confs) / len(matching_confs)

        # Require majority agreement inside the sliding window
        min_votes = max(2, len(self._history) // 2 + 1)
        if top_count < min_votes or smoothed_conf < self.confidence_threshold:
            return SmoothingResult(
                raw_label=label,
                raw_confidence=confidence,
                smoothed_label=None,
                smoothed_confidence=smoothed_conf,
                committed_letter=None,
                dwell_progress=0.0,
            )

        if smoothed_label == self._current_hold_label:
            self._hold_count += 1
        else:
            self._current_hold_label = smoothed_label
            self._hold_count = 1
            self._committed_for_current_hold = False

        committed_letter: str | None = None
        if not self._committed_for_current_hold and self._hold_count >= self.dwell_frames:
            committed_letter = smoothed_label
            self._committed_for_current_hold = True

        dwell_progress = (
            1.0
            if self._committed_for_current_hold
            else min(1.0, self._hold_count / self.dwell_frames)
        )

        return SmoothingResult(
            raw_label=label,
            raw_confidence=confidence,
            smoothed_label=smoothed_label,
            smoothed_confidence=smoothed_conf,
            committed_letter=committed_letter,
            dwell_progress=dwell_progress,
        )
