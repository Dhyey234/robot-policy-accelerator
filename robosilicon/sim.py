"""Headless tabletop simulator, camera front end, and privileged demonstrator."""

from dataclasses import dataclass

import numpy as np

SIZE = 40
HORIZON = 30
MAX_STEP = 0.20
GRASP_RADIUS = 0.17
PLACE_RADIUS = 0.18
OBJECT_COLORS = ((238, 79, 91), (37, 169, 245))
TARGET_COLORS = ((255, 196, 73), (105, 230, 166))
PALETTE = np.array((*OBJECT_COLORS, *TARGET_COLORS), dtype=np.uint8)


def rgb_codes(image: np.ndarray) -> np.ndarray:
    red, green, blue = np.moveaxis(image.astype(np.uint32), -1, 0)
    return (red << 16) | (green << 8) | blue


PALETTE_CODES = rgb_codes(PALETTE)
AXIS = np.arange(SIZE, dtype=np.float32) * (2 / (SIZE - 1)) - 1
FEATURES = 16


@dataclass
class Observation:
    image: np.ndarray
    robot: np.ndarray
    holding: bool
    task: tuple[int, int]


def preprocess(obs: Observation) -> np.ndarray:
    """Recover normalized color centroids and append proprioception and task bits."""
    matches = rgb_codes(obs.image)[:, :, None] == PALETTE_CODES
    hist_x = matches.sum(axis=0, dtype=np.int32)
    hist_y = matches.sum(axis=1, dtype=np.int32)
    counts = hist_x.sum(axis=0)
    if np.any(counts == 0):
        raise ValueError("camera observation is missing a palette marker")
    positions = np.stack((AXIS @ hist_x, AXIS @ hist_y), axis=-1) / counts[:, None]
    obj, target = obs.task
    features = np.empty(FEATURES, dtype=np.float32)
    features[:8] = positions[[obj, 2 + target, 1 - obj, 3 - target]].reshape(-1)
    features[8:11] = (*obs.robot, float(obs.holding))
    features[11:15] = (obj == 0, obj == 1, target == 0, target == 1)
    features[15] = 0.0
    return features


class Tabletop:
    """Kinematic XY gripper in a bounded workspace with attach/release contact."""

    def __init__(self, seed: int):
        rng = np.random.default_rng(seed)
        points: list[np.ndarray] = []
        while len(points) < 4:
            point = rng.uniform(-0.78, 0.78, size=2).astype(np.float32)
            if all(np.max(np.abs(point - old)) >= 0.46 for old in points):
                points.append(point)
        self.objects = np.stack(points[:2])
        self.targets = np.stack(points[2:])
        self.robot = rng.uniform(-0.8, 0.8, size=2).astype(np.float32)
        self.task = (int(rng.integers(2)), int(rng.integers(2)))
        self.held: int | None = None
        self.steps = 0
        self.done = False
        self.success = False
        self.reason = "running"

    def observe(self) -> Observation:
        image = np.full((SIZE, SIZE, 3), (25, 35, 52), dtype=np.uint8)
        for point, color in zip(self.targets, TARGET_COLORS):
            x, y = pixel(point)
            image[y - 2:y + 3, x - 2:x + 3] = color
            image[y - 1:y + 2, x - 1:x + 2] = (25, 35, 52)
        # Draw stationary objects before the carried object so every
        # palette remains detectable when the wrist crosses another marker.
        for index, (point, color) in enumerate(zip(self.objects, OBJECT_COLORS)):
            x, y = pixel(point)
            if index == self.held:
                continue
            image[y - 1:y + 2, x - 1:x + 2] = color
        if self.held is not None:
            x, y = pixel(self.objects[self.held])
            # Preserve any underlying marker, keeping a centroid for each object.
            crop = image[y - 1:y + 2, x - 1:x + 2]
            background = np.all(crop == (25, 35, 52), axis=-1)
            if np.any(background):
                crop[background] = OBJECT_COLORS[self.held]
            else:
                # The wrist can exactly occlude another marker. Put the carried
                # marker on its center pixel while keeping the surrounding pixels.
                image[y, x] = OBJECT_COLORS[self.held]
        return Observation(image, self.robot.copy(), self.held is not None, self.task)

    def expert(self) -> np.ndarray:
        obj, target = self.task
        carrying = self.held is not None
        waypoint = self.targets[target] if carrying else self.objects[obj]
        delta = waypoint - self.robot
        distance = float(np.max(np.abs(delta)))
        # Positive asks to close. The expert's offset leaves contact margin.
        close = (distance - 0.082) if carrying else (0.088 - distance)
        return np.array((*delta, np.clip(close * 3.5, -1, 1)), dtype=np.float32)

    def step(self, action: np.ndarray) -> None:
        if self.done:
            raise RuntimeError("reset is required after a terminal decision")
        dx, dy, close = action
        attached = False
        # Grip is applied at the observed pose before translation. On a
        # successful attach or release this step is reserved for the gripper.
        if self.held is not None and close < 0:
            obj, target = self.task
            distance = np.max(np.abs(self.objects[self.held] - self.targets[target]))
            self.success = self.held == obj and bool(distance <= PLACE_RADIUS)
            self.reason = "placed" if self.success else "incorrect release"
            self.held = None
            self.done = True
        elif self.held is None and close >= 0:
            distances = np.max(np.abs(self.objects - self.robot), axis=1)
            nearest = int(np.argmin(distances))
            if distances[nearest] <= GRASP_RADIUS:
                self.held = nearest
                self.objects[nearest] = self.robot
                attached = True
        if not self.done and not attached:
            self.robot = np.clip(
                self.robot + np.clip((dx, dy), -MAX_STEP, MAX_STEP), -0.90, 0.90
            ).astype(np.float32)
            if self.held is not None:
                self.objects[self.held] = self.robot
        self.steps += 1
        if not self.done and self.steps >= HORIZON:
            self.done = True
            self.reason = "timeout"


def pixel(point: np.ndarray) -> tuple[int, int]:
    x, y = np.clip(np.rint((point + 1) * ((SIZE - 1) / 2)), 2, SIZE - 3)
    return int(x), int(y)
