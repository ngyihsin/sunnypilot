# Speed camera data

`taiwan.csv` is a snapshot of 2027-01-01. Run `../update_data.py --roads roads.json` to refresh it; the script explains which roads it needs.

| Rows | Source | License |
| :--- | :--- | :--- |
| `npa_*` | 內政部警政署「[測速執法設置點](https://data.gov.tw/dataset/7320)」 | [政府資料開放授權條款－第1版](https://data.gov.tw/license) |
| `osm_*` | © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |

Both were collected and cleaned up by [opview-osm](https://github.com/herizon1054/opview-osm). Because of the OpenStreetMap rows,
the file as a whole is available under ODbL 1.0.

- OpenStreetMap sites next to a police site are left out, as they are the same camera without its direction.
- `limit_kph` is 0 when it is unknown.
- `heading_deg` is the direction of travel that is enforced. It is empty for both directions, or when the source only names a place.
- `heading_exact` is 1 when the heading was measured on the OpenStreetMap carriageway. Otherwise it is the nominal compass point.
- `avg_zone` is 1 for 區間測速. The source has one position per zone and doesn't say which end it is.
