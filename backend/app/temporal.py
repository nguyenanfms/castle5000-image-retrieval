"""Rank time evidence for the single Castle5000 camera stream."""
import numpy as np

from .events import frame_key


def evidence_strength(scores):
    low, high = np.percentile(scores, [90, 99])
    return np.clip((scores - low) / max(high - low, 1e-6), 0, 1)


class Timeline:
    def __init__(self, image_ids):
        frames = []
        for index, image_id in enumerate(image_ids):
            key = frame_key(image_id)
            if key and 0 <= key[0] < 24 and 0 <= key[1] < 3600:
                frames.append((3600 * key[0] + key[1], index))
        self.times, self.indices = np.asarray(sorted(frames), dtype=int).reshape(-1, 2).T
        self.size = len(image_ids)

    def score(self, temporal, text_scores, evidence=None):
        scores = np.zeros(len(self.times))
        if temporal.time_windows:
            minutes = self.times // 60
            windows = []
            for window in temporal.time_windows:
                # Arc starting at start_minute, including windows that cross midnight.
                offset = (minutes - window.start_minute) % 1440
                width = (window.end_minute - window.start_minute) % 1440
                distance = np.where(offset <= width, 0, np.minimum(offset - width, 1440 - offset))
                windows.append(window.weight * np.exp(-0.5 * (distance / window.sigma_minutes) ** 2))
            scores += 0.30 * np.maximum.reduce(windows)
        if temporal.context:
            context = []
            for item in temporal.context:
                strength = evidence_strength(text_scores[item.description_en])[self.indices]
                matches = np.full(len(self.times), -1) if evidence is not None else None
                context.append(self.context_scores(strength, item.direction, matches))
                if matches is not None:
                    evidence.append((item, {
                        int(self.indices[i]): (int(self.indices[j]), int(self.times[j] - self.times[i]))
                        for i, j in enumerate(matches) if j >= 0
                    }))
            scores += 0.45 * np.mean(context, axis=0)
        if temporal.boundary:
            strength = evidence_strength(text_scores[temporal.boundary.description_en])[self.indices]
            scores += 0.25 * self.boundary_scores(strength, temporal.boundary.position)
        result = np.zeros(self.size)
        result[self.indices] = scores
        return result

    def context_scores(self, strength, direction, matches=None):
        times = self.times
        if direction == "before":
            left = np.searchsorted(times, times - 120)
            right = np.searchsorted(times, times)
        else:
            left = np.searchsorted(times, times, side="right")
            right = np.searchsorted(times, times + 120, side="right")
        scores = np.zeros(len(times))
        for i, (start, stop) in enumerate(zip(left, right)):
            values = strength[start:stop] * np.exp(-abs(times[start:stop] - times[i]) / 60)
            scores[i] = np.max(values, initial=0)
            if matches is not None and scores[i] > 0:
                matches[i] = start + np.argmax(values)
        return scores

    def boundary_scores(self, strength, position):
        matches = np.flatnonzero(strength >= 0.5)
        breaks = (np.diff(matches) != 1) | (np.diff(self.times[matches]) > 30)
        scores = np.zeros(len(self.times))
        if not matches.size:
            return scores
        first = position == "first"
        for run in np.split(matches, np.flatnonzero(breaks) + 1):
            edge = run[0] if first else run[-1]
            outside = edge - 1 if first else edge + 1
            observed = (0 <= outside < len(self.times)
                        and abs(self.times[edge] - self.times[outside]) <= 30
                        and strength[outside] < 0.5)
            confidence = 1 if observed else 0.5
            scores[run] = confidence * strength[run] * np.exp(-abs(self.times[run] - self.times[edge]) / 10)
        return scores
