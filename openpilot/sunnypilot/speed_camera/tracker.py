"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from openpilot.common.constants import CV
from openpilot.sunnypilot.speed_camera.database import CameraDatabase

METERS_PER_DEG = math.radians(1.0) * 6371007.2

# how far ahead to warn: about 22 s of driving
WARN_TIME = 22.0  # s
WARN_DISTANCE = (300.0, 800.0)  # m
# how far ahead to warn again when still too fast
NEAR_TIME = 6.0  # s
NEAR_DISTANCE = (100.0, 250.0)  # m

MIN_SPEED = 5.0  # m/s, GPS heading is unreliable below this

# The site has to be in a cone ahead: (width at the car in m, widening per m ahead).
# It is narrow for a new site so that parallel roads stay out, and wide for a followed one so that curves don't lose it.
CONE_NEW = (30.0, 0.15)
CONE_FOLLOWED = (50.0, 0.5)

MAX_HEADING_ERROR_EXACT = 60.0  # deg
# Most published directions are compass points ("southbound"), which a road only roughly follows
MAX_HEADING_ERROR = 75.0  # deg
# Freeway directions are nominal for the whole route. Rather warn for both directions than for none.
MAX_HEADING_ERROR_FREEWAY = 100.0  # deg

# Much faster than the limit of a city street means that the car is on the freeway above or next to it.
# Telling the driver to slow down to 50 km/h there would be dangerous.
MAX_PLAUSIBLE_EXCESS = 35.0  # km/h

SAME_SITE_DISTANCE = 250.0  # m, the sources disagree by up to this much on where a camera is
PASSED_DISTANCE = 80.0  # m, a site that gets behind the car from closer than this was passed
FORGET_DISTANCE = 1000.0  # m
FORGET_PASSED_DISTANCE = 300.0  # m

AHEAD_ALERT_TIME = 4.0  # s
OVERSPEED_ALERT_TIME = 3.0  # s
OVERSPEED_REPEAT_TIME = 6.0  # s


class CameraAlert(IntEnum):
  none = 0
  ahead = 1
  overspeed = 2


@dataclass(frozen=True)
class CameraState:
  camera_ahead: bool = False
  distance: float = 0.0  # m, straight line
  limit_kph: int = 0  # 0 when unknown
  avg_zone: bool = False
  overspeed: bool = False
  alert: CameraAlert = CameraAlert.none


def heading_error(a: np.ndarray, b: float) -> np.ndarray:
  return np.abs((a - b + 180.0) % 360.0 - 180.0)


class SpeedCameraTracker:
  def __init__(self, db: CameraDatabase):
    self._db = db
    self._max_heading_error = np.select([db.heading_exact, db.freeway], [MAX_HEADING_ERROR_EXACT, MAX_HEADING_ERROR_FREEWAY], MAX_HEADING_ERROR)
    self.reset()

  def reset(self) -> None:
    self._target: int | None = None
    self._announced: dict[int, bool] = {}  # site -> whether it was passed
    self._ahead_until = -math.inf
    self._overspeed_until = -math.inf
    self._overspeed_next = -math.inf

  def _offsets(self, latitude: float, longitude: float) -> tuple[np.ndarray, np.ndarray]:
    north = (self._db.latitude - latitude) * METERS_PER_DEG
    east = (self._db.longitude - longitude) * METERS_PER_DEG * math.cos(math.radians(latitude))
    return north, east

  def _forget_distant(self, dist: np.ndarray) -> None:
    self._announced = {i: passed for i, passed in self._announced.items()
                       if dist[i] < (FORGET_PASSED_DISTANCE if passed else FORGET_DISTANCE)}

  def _was_announced(self, site: int, north: np.ndarray, east: np.ndarray) -> bool:
    return any(math.hypot(north[i] - north[site], east[i] - east[site]) < SAME_SITE_DISTANCE and
               self._db.limit_kph[i] == self._db.limit_kph[site] for i in self._announced)

  def update(self, t: float, latitude: float, longitude: float, heading_deg: float, v_ego: float) -> CameraState:
    north, east = self._offsets(latitude, longitude)
    dist = np.hypot(north, east)
    self._forget_distant(dist)

    h = math.radians(heading_deg)
    ahead = north * math.cos(h) + east * math.sin(h)
    lateral = np.abs(east * math.cos(h) - north * math.sin(h))

    # drop the followed site once it is passed or the car turned away
    if self._target is not None:
      i = self._target
      if ahead[i] <= 0.0 or lateral[i] > CONE_FOLLOWED[0] + CONE_FOLLOWED[1] * ahead[i] or dist[i] > FORGET_DISTANCE:
        if ahead[i] <= 0.0 and dist[i] < PASSED_DISTANCE:
          self._announced[i] = True
        self._clear_target()

    if v_ego >= MIN_SPEED:
      warn_distance = float(np.clip(v_ego * WARN_TIME, *WARN_DISTANCE))
      # NaN (both directions or unknown) never counts as the wrong way
      wrong_way = heading_error(self._db.heading_deg, heading_deg) > self._max_heading_error
      other_road = ~self._db.freeway & (self._db.limit_kph > 0) & (v_ego * CV.MS_TO_KPH > self._db.limit_kph + MAX_PLAUSIBLE_EXCESS)
      candidates = np.flatnonzero((ahead > 0.0) & (dist < warn_distance) & ~wrong_way & ~other_road &
                                  (lateral < CONE_NEW[0] + CONE_NEW[1] * ahead))
      if len(candidates):
        nearest = int(candidates[np.argmin(dist[candidates])])
        if self._target is None or dist[nearest] < dist[self._target]:
          self._clear_target()
          self._target = nearest
          if not self._was_announced(nearest, north, east):
            self._ahead_until = t + AHEAD_ALERT_TIME
          self._announced[nearest] = False

    if self._target is None:
      return CameraState()

    i = self._target
    distance = float(dist[i])
    limit_kph = int(self._db.limit_kph[i])
    overspeed = 0 < limit_kph < round(v_ego * CV.MS_TO_KPH)
    near = distance < float(np.clip(v_ego * NEAR_TIME, *NEAR_DISTANCE))

    if near and overspeed and t >= self._overspeed_next:
      self._overspeed_until = t + OVERSPEED_ALERT_TIME
      self._overspeed_next = t + OVERSPEED_REPEAT_TIME

    if overspeed and t < self._overspeed_until:
      alert = CameraAlert.overspeed
    elif t < self._ahead_until:
      alert = CameraAlert.ahead
    else:
      alert = CameraAlert.none

    return CameraState(True, distance, limit_kph, bool(self._db.avg_zone[i]), overspeed, alert)

  def _clear_target(self) -> None:
    self._target = None
    self._ahead_until = self._overspeed_until = self._overspeed_next = -math.inf
