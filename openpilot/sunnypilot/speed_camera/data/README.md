# Speed camera data

`taiwan.csv` is a snapshot of 2027-01-01. Run `../update_data.py` to refresh it; the script explains which files it needs.

| Rows | Source | License |
| :--- | :--- | :--- |
| `npa_*` | 內政部警政署「[測速執法設置點](https://data.gov.tw/dataset/7320)」 | [政府資料開放授權條款－第1版](https://data.gov.tw/license) |
| `tw-*` | 內政部警政署、國道公路警察局及各縣市警察局的固定式測速、區間測速名單與公告，由 [Pamogug](https://github.com/shuili1013/Pamogug) 合併；各來源見其 `official.points` 的 `sources` | [政府資料開放授權條款－第1版](https://data.gov.tw/license)，部分為各機關網站宣告（註明出處即可改作） |
| `osm_*` | © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |

`npa_*` and `osm_*` were collected and cleaned up by [opview-osm](https://github.com/herizon1054/opview-osm). The lists were compared and modified:
limits and directions of `npa_*` follow the county and freeway police lists where those differ, or the lower limit if that can't be settled.
The direction at the start of a zone is from the kilometre signs of the provincial highways
([交通部公路局省道里程坐標](https://data.gov.tw/dataset/7040), same license).
The agencies do not endorse this project. Because of the OpenStreetMap rows,
the file as a whole is available under ODbL 1.0.

- OpenStreetMap sites next to a police site are left out, as they are the same camera without its direction.
- `limit_kph` is 0 when it is unknown.
- `heading_deg` is the direction of travel that is enforced. It is empty for both directions, or when the source only names a place.
- `heading_exact` is 1 when the heading was measured on the OpenStreetMap carriageway. Otherwise it is the nominal compass point.
- `avg_zone` is 1 for 區間測速. With `zone_length` and `zone_end_*` the site is the start. Without, it is one position in the zone, and it isn't known which.
- `main_road` is 1 for a site on a freeway itself. Some lists name the freeway for its ramps and for streets below it, those have 0.
- `confidence` is 2 for a site on the NPA list or in an original county file, 1 for one that only the merged list has (announced, but never
  "Slow Down"), and 0 for one that only OpenStreetMap has (sign only).
