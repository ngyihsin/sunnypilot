"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import csv
import os
from dataclasses import dataclass

import numpy as np

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "taiwan.csv")
FIELDS = ("id", "latitude", "longitude", "limit_kph", "heading_deg", "heading_exact", "avg_zone", "freeway")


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

  def __len__(self) -> int:
    return len(self.ids)

  @classmethod
  def from_rows(cls, rows: list[dict]) -> "CameraDatabase":
    return cls(
      ids=[r["id"] for r in rows],
      latitude=np.array([float(r["latitude"]) for r in rows], dtype=np.float64),
      longitude=np.array([float(r["longitude"]) for r in rows], dtype=np.float64),
      limit_kph=np.array([int(r["limit_kph"]) for r in rows], dtype=np.int64),
      heading_deg=np.array([float(r["heading_deg"]) if r["heading_deg"] not in ("", None) else np.nan for r in rows], dtype=np.float64),
      heading_exact=np.array([bool(int(r["heading_exact"])) for r in rows], dtype=bool),
      avg_zone=np.array([bool(int(r["avg_zone"])) for r in rows], dtype=bool),
      freeway=np.array([bool(int(r["freeway"])) for r in rows], dtype=bool),
    )

  @classmethod
  def load(cls, path: str = DATA_PATH) -> "CameraDatabase":
    with open(path, encoding="utf-8", newline="") as f:
      return cls.from_rows(list(csv.DictReader(f)))
