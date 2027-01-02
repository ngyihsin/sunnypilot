"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import csv
import os
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "taiwan.csv")
FIELDS = ("id", "latitude", "longitude", "limit_kph", "heading_deg", "heading_exact", "avg_zone", "freeway", "main_road",
          "confidence", "zone_end_latitude", "zone_end_longitude", "zone_length")


class Confidence(IntEnum):
  sign = 0  # only shown, such as an OpenStreetMap site that no official list has
  announce = 1  # also announced, but the driver isn't told to slow down
  full = 2


@dataclass(frozen=True)
class CameraDatabase:
  """Camera sites as parallel arrays, so that every site can be checked on every update."""
  ids: list[str]
  latitude: np.ndarray
  longitude: np.ndarray
  limit_kph: np.ndarray  # 0 when unknown
  heading_deg: np.ndarray  # travel direction that is enforced, NaN when both or unknown
  heading_exact: np.ndarray  # measured on the road, instead of a compass point such as "southbound"
  avg_zone: np.ndarray
  freeway: np.ndarray
  main_road: np.ndarray  # of the freeway, not one of its ramps or a street below it
  confidence: np.ndarray
  # average speed zones with both ends: the site is where it starts. NaN and 0 otherwise.
  zone_end_latitude: np.ndarray
  zone_end_longitude: np.ndarray
  zone_length: np.ndarray  # m, along the road

  def __len__(self) -> int:
    return len(self.ids)

  @classmethod
  def from_rows(cls, rows: list[dict]) -> "CameraDatabase":
    def number(row: dict, key: str) -> float:
      return float(row[key]) if row[key] not in ("", None) else np.nan

    return cls(
      ids=[r["id"] for r in rows],
      latitude=np.array([float(r["latitude"]) for r in rows], dtype=np.float64),
      longitude=np.array([float(r["longitude"]) for r in rows], dtype=np.float64),
      limit_kph=np.array([int(r["limit_kph"]) for r in rows], dtype=np.int64),
      heading_deg=np.array([number(r, "heading_deg") for r in rows], dtype=np.float64),
      heading_exact=np.array([bool(int(r["heading_exact"])) for r in rows], dtype=bool),
      avg_zone=np.array([bool(int(r["avg_zone"])) for r in rows], dtype=bool),
      freeway=np.array([bool(int(r["freeway"])) for r in rows], dtype=bool),
      main_road=np.array([bool(int(r["main_road"])) for r in rows], dtype=bool),
      confidence=np.array([int(r["confidence"]) for r in rows], dtype=np.int64),
      zone_end_latitude=np.array([number(r, "zone_end_latitude") for r in rows], dtype=np.float64),
      zone_end_longitude=np.array([number(r, "zone_end_longitude") for r in rows], dtype=np.float64),
      zone_length=np.array([float(r["zone_length"] or 0) for r in rows], dtype=np.float64),
    )

  @classmethod
  def load(cls, path: str = DATA_PATH) -> "CameraDatabase":
    with open(path, encoding="utf-8", newline="") as f:
      return cls.from_rows(list(csv.DictReader(f)))
