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

# Much faster than the limit of a city street may mean that the car is on the freeway above or next to it. Telling the driver
# to slow down to 50 km/h there would be dangerous, so the camera is then only shown, without calling it overspeed.
MAX_PLAUSIBLE_EXCESS = 20.0  # km/h

SAME_SITE_DISTANCE = 250.0  # m, the sources disagree by up to this much on where a camera is
PASSED_DISTANCE = 80.0  # m, a site that gets behind the car from closer than this was passed
FORGET_DISTANCE = 1000.0  # m
FORGET_PASSED_DISTANCE = 300.0  # m
FORGET_TIME = 30.0  # s, a curve hides a site for less than this, going round the block takes longer
TURNED_AWAY = 120.0  # deg, more than a curve in front of the camera
ZONE_DISTANCE = 3000.0  # m, how long to show that an average speed zone may go on. Its real length is unknown.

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
  zone_may_continue: bool = False  # passed the listed position of an average speed zone, the limit is still set
  alert: CameraAlert = CameraAlert.none


@dataclass
class Announcement:
  t: float  # last time that the site was followed
  heading_deg: float  # of the car
  passed: bool = False


def heading_error(a, b: float):
  return np.abs((a - b + 180.0) % 360.0 - 180.0)


class SpeedCameraTracker:
  def __init__(self, db: CameraDatabase):
    self._db = db
    self._max_heading_error = np.select([db.heading_exact, db.freeway], [MAX_HEADING_ERROR_EXACT, MAX_HEADING_ERROR_FREEWAY], MAX_HEADING_ERROR)
    self.reset()

  def reset(self) -> None:
    self._target: int | None = None
    self._group: set[int] = set()  # the target and its other records
    self._zone: int | None = None  # average speed zone that the car may be in
    self._announced: dict[int, Announcement] = {}
    self._ahead_until = -math.inf
    self._overspeed_until = -math.inf
    self._overspeed_next = -math.inf

  def _offsets(self, latitude: float, longitude: float) -> tuple[np.ndarray, np.ndarray]:
    north = (self._db.latitude - latitude) * METERS_PER_DEG
    east = (self._db.longitude - longitude) * METERS_PER_DEG * math.cos(math.radians(latitude))
    return north, east

  def _forget(self, t: float, dist: np.ndarray) -> None:
    self._announced = {i: a for i, a in self._announced.items()
                       if (dist[i] < FORGET_PASSED_DISTANCE if a.passed else t - a.t < FORGET_TIME)}

  def _was_announced(self, site: int, heading_deg: float, from_site: np.ndarray) -> bool:
    limits = self._db.limit_kph
    return any(from_site[i] < SAME_SITE_DISTANCE and (limits[i] == limits[site] or 0 in (limits[i], limits[site])) and
               heading_error(a.heading_deg, heading_deg) < 90.0 for i, a in self._announced.items())

  def _limit(self, v_kph: float) -> tuple[int, bool]:
    """Limit at the target, and whether the car is over it. The records of one camera can disagree, or leave the limit out."""
    known = [i for i in self._group if self._db.limit_kph[i] > 0]
    plausible = [i for i in known if self._is_plausible(i, v_kph)]
    limit = min((int(self._db.limit_kph[i]) for i in plausible or known), default=0)
    return limit, bool(plausible) and limit < round(v_kph)

  def _is_plausible(self, site: int, v_kph: float) -> bool:
    return bool(self._db.freeway[site]) or v_kph <= self._db.limit_kph[site] + MAX_PLAUSIBLE_EXCESS

  def update(self, t: float, latitude: float, longitude: float, heading_deg: float, v_ego: float) -> CameraState:
    north, east = self._offsets(latitude, longitude)
    dist = np.hypot(north, east)
    self._forget(t, dist)

    h = math.radians(heading_deg)
    ahead = north * math.cos(h) + east * math.sin(h)
    lateral = np.abs(east * math.cos(h) - north * math.sin(h))
    # NaN (both directions or unknown) never counts as the wrong way
    site_heading_error = heading_error(self._db.heading_deg, heading_deg)
    in_sight = (ahead > 0.0) & ~(site_heading_error > self._max_heading_error) & (lateral < CONE_NEW[0] + CONE_NEW[1] * ahead)

    # drop the followed site once it is passed or the car turned away
    if self._target is not None:
      i = self._target
      passed = ahead[i] <= 0.0 and dist[i] < PASSED_DISTANCE
      if passed:
        self._announced[i].passed = True
        self._zone = i if self._db.avg_zone[i] else None
      if (passed or ahead[i] <= 0.0 or lateral[i] > CONE_FOLLOWED[0] + CONE_FOLLOWED[1] * ahead[i] or
          dist[i] > FORGET_DISTANCE or site_heading_error[i] > TURNED_AWAY):
        self._clear_target()

    if v_ego >= MIN_SPEED:
      candidates = np.flatnonzero(in_sight & (dist < float(np.clip(v_ego * WARN_TIME, *WARN_DISTANCE))))
      if len(candidates):
        nearest = int(candidates[np.argmin(dist[candidates])])
        if self._target is None or dist[nearest] < dist[self._target]:
          self._clear_target()
          self._target = nearest
          if not self._was_announced(nearest, heading_deg, self._distance_from(nearest, north, east)):
            self._ahead_until = t + AHEAD_ALERT_TIME

    v_kph = v_ego * CV.MS_TO_KPH
    if self._target is None:
      if self._zone is not None and dist[self._zone] > ZONE_DISTANCE:
        self._zone = None
      if self._zone is None:
        return CameraState()
      self._group = {self._zone}
      limit_kph, overspeed = self._limit(v_kph)
      return CameraState(limit_kph=limit_kph, avg_zone=True, overspeed=overspeed, zone_may_continue=True)

    i = self._target
    self._group |= {i, *np.flatnonzero(in_sight & (self._distance_from(i, north, east) < SAME_SITE_DISTANCE)).tolist()}
    for k in self._group:
      self._announced[k] = Announcement(t, heading_deg)

    distance = float(dist[i])
    limit_kph, overspeed = self._limit(v_kph)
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

    return CameraState(True, distance, limit_kph, bool(self._db.avg_zone[i]), overspeed, alert=alert)

  @staticmethod
  def _distance_from(site: int, north: np.ndarray, east: np.ndarray) -> np.ndarray:
    return np.hypot(north - north[site], east - east[site])

  def _clear_target(self) -> None:
    self._target = None
    self._group = set()
    self._ahead_until = self._overspeed_until = self._overspeed_next = -math.inf
