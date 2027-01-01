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
from openpilot.sunnypilot.speed_camera.database import CameraDatabase, Confidence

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
# Directions of freeways and of average speed zones are nominal for the whole route. Rather warn for both directions than for none.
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
ZONE_SLACK = 300.0  # m, for the published length of a zone and the position of its ends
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
  zone_distance_left: float = 0.0  # m
  zone_average: float = 0.0  # m/s
  zone_may_continue: bool = False  # passed the listed position of an average speed zone, the limit is still set
  alert: CameraAlert = CameraAlert.none


@dataclass
class Announcement:
  t: float  # last time that the site was followed
  heading_deg: float  # of the car
  passed: bool = False


@dataclass
class Zone:
  """The average speed zone that the car is in."""
  site: int
  start_t: float
  t: float
  length: float
  travelled: float = 0.0

  def advance(self, t: float, v_ego: float) -> None:
    self.travelled += v_ego * (t - self.t)
    self.t = t

  @property
  def left(self) -> float:
    return max(self.length - self.travelled, 1.0)

  @property
  def average(self) -> float:
    return self.travelled / max(self.t - self.start_t, 1e-3)


def heading_error(a, b: float):
  return np.abs((a - b + 180.0) % 360.0 - 180.0)


class SpeedCameraTracker:
  def __init__(self, db: CameraDatabase):
    self._db = db
    self._max_heading_error = np.select([db.heading_exact, db.freeway | (db.zone_length > 0)], [MAX_HEADING_ERROR_EXACT, MAX_HEADING_ERROR_FREEWAY],
                                        MAX_HEADING_ERROR)
    self.reset()

  def reset(self) -> None:
    self._target: int | None = None
    self._group: set[int] = set()  # the target and its other records
    self._chimed = False  # for the current target
    self._zone: Zone | None = None
    self._open_zone: int | None = None  # average speed zone that the car may be in, without a known end
    self._prev_ahead: np.ndarray | None = None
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
    best = max((self._db.confidence[i] for i in known), default=Confidence.sign)
    known = [i for i in known if self._db.confidence[i] == best]
    plausible = [i for i in known if self._is_plausible(i, v_kph)]
    limit = min((int(self._db.limit_kph[i]) for i in plausible or known), default=0)
    return limit, bool(plausible and best == Confidence.full and limit < round(v_kph))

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
        if i in self._announced:
          self._announced[i].passed = True
        self._open_zone = i if self._db.avg_zone[i] and not self._db.zone_length[i] else None
      if (passed or ahead[i] <= 0.0 or lateral[i] > CONE_FOLLOWED[0] + CONE_FOLLOWED[1] * ahead[i] or
          dist[i] > FORGET_DISTANCE or site_heading_error[i] > TURNED_AWAY):
        self._clear_target()

    self._update_zone(t, latitude, longitude, heading_deg, v_ego, ahead, dist, ~(site_heading_error > self._max_heading_error))

    if v_ego >= MIN_SPEED:
      candidates = np.flatnonzero(in_sight & (dist < float(np.clip(v_ego * WARN_TIME, *WARN_DISTANCE))))
      if len(candidates):
        # a site that is only shown must not hide one that is announced
        def order(i: int) -> tuple[bool, float]:
          return self._db.confidence[i] == Confidence.sign, float(dist[i])

        best = min(candidates.tolist(), key=order)
        if self._target is None or order(best) < order(self._target):
          self._clear_target()
          self._target = best

    v_kph = v_ego * CV.MS_TO_KPH
    if self._target is None:
      if self._zone is not None:
        return self._zone_state()
      if self._open_zone is not None and dist[self._open_zone] > ZONE_DISTANCE:
        self._open_zone = None
      if self._open_zone is None:
        return CameraState()
      self._group = {self._open_zone}
      limit_kph, overspeed = self._limit(v_kph)
      return CameraState(limit_kph=limit_kph, avg_zone=True, overspeed=overspeed, zone_may_continue=True)

    i = self._target
    self._group |= {i, *np.flatnonzero(in_sight & (self._distance_from(i, north, east) < SAME_SITE_DISTANCE)).tolist()}
    official = [k for k in self._group if self._db.confidence[k] >= Confidence.announce]
    if official and not self._chimed:
      self._chimed = True
      first = min(official, key=lambda k: dist[k])
      if not self._was_announced(first, heading_deg, self._distance_from(first, north, east)):
        self._ahead_until = t + AHEAD_ALERT_TIME
    for k in official:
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

    return CameraState(True, distance, limit_kph, bool(self._db.avg_zone[i]), overspeed,
                       zone_distance_left=float(self._db.zone_length[i]), alert=alert)

  def update_without_position(self, t: float, v_ego: float) -> CameraState:
    """Only an average speed zone can go on without a position, such as in a tunnel."""
    self._clear_target()
    self._prev_ahead = None
    if self._zone is not None:
      self._zone.advance(t, v_ego)
      if self._zone.travelled > self._zone.length + ZONE_SLACK:
        self._zone = None
    return self._zone_state() if self._zone is not None else CameraState()

  def _zone_state(self) -> CameraState:
    assert self._zone is not None
    limit_kph = int(self._db.limit_kph[self._zone.site])
    average = self._zone.average
    return CameraState(limit_kph=limit_kph, avg_zone=True, overspeed=0 < limit_kph < round(average * CV.MS_TO_KPH),
                       zone_distance_left=self._zone.left, zone_average=average)

  def _update_zone(self, t: float, latitude: float, longitude: float, heading_deg: float, v_ego: float,
                   ahead: np.ndarray, dist: np.ndarray, right_way: np.ndarray) -> None:
    zone = self._zone
    if zone is not None:
      zone.advance(t, v_ego)
      north = (self._db.zone_end_latitude[zone.site] - latitude) * METERS_PER_DEG
      east = (self._db.zone_end_longitude[zone.site] - longitude) * METERS_PER_DEG * math.cos(math.radians(latitude))
      to_end = math.hypot(north, east)
      h = math.radians(heading_deg)
      at_end = to_end < PASSED_DISTANCE and north * math.cos(h) + east * math.sin(h) <= 0.0
      # a straight line can't be longer than the road that is left, so then the car took another road
      left_road = to_end > zone.length - zone.travelled + ZONE_SLACK
      if at_end or left_road:
        self._zone = None

    if self._prev_ahead is not None:
      starts = np.flatnonzero((self._db.zone_length > 0) & (self._prev_ahead > 0.0) & (ahead <= 0.0) & (dist < PASSED_DISTANCE) & right_way)
      if len(starts):
        i = int(starts[np.argmin(dist[starts])])
        self._zone = Zone(i, t, t, float(self._db.zone_length[i]))
        self._open_zone = None
    self._prev_ahead = ahead

  @staticmethod
  def _distance_from(site: int, north: np.ndarray, east: np.ndarray) -> np.ndarray:
    return np.hypot(north - north[site], east - east[site])

  def _clear_target(self) -> None:
    self._target = None
    self._group = set()
    self._chimed = False
    self._ahead_until = self._overspeed_until = self._overspeed_next = -math.inf
