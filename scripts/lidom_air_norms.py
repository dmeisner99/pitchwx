"""Write dashboard/lidom-air.json: park facts and each game's air density.

Densities come from airport METARs (public NOAA data) and the park table. The file holds no
MLB pitch data; game numbers are only used to look up the air a pitcher has thrown in.

    python scripts/lidom_air_norms.py --season 2026 --data $PITCHWX_DATA_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from pitchwx.lidom import config

STATIONS = {
    "MDJB": "La Isabela", "MDSD": "Las Américas", "MDST": "Cibao", "MDLR": "La Romana",
    "MDCY": "El Catey",
}


def air_norms(air: pd.DataFrame) -> dict:
    """Park averages, ranges and one density per game (the first night of a suspended game)."""
    air = air[pd.to_numeric(air["rho"], errors="coerce").notna()]
    parks = {}
    for _, park in config.load_lidom_parks().iterrows():
        venue = int(park["venue_id"])
        rho = air.loc[air["venue_id"] == venue, "rho"]
        parks[str(venue)] = {
            "name": park["park"], "elevation_ft": float(park["elevation_ft"]),
            "cf_deg": float(park["cf_bearing_deg"]),
            "stations": [s for s in (park["station"], park["backup_station"]) if pd.notna(s)],
            "mean": round(float(rho.mean()), 4), "low": round(float(rho.min()), 4),
            "high": round(float(rho.max()), 4), "games": int(len(rho)),
        }
    first = air.sort_values("air_segment").drop_duplicates("game_pk")
    return {
        "through": str(pd.to_datetime(air["first_pitch_utc"], utc=True).max().date()),
        "ref": round(float(air["rho"].mean()), 5), "stations": STATIONS, "parks": parks,
        "games": {str(int(pk)): round(float(r), 4)
                  for pk, r in zip(first["game_pk"], first["rho"], strict=True)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--data", type=Path, default=Path(config.data_dir()))
    parser.add_argument("--out", type=Path, default=Path("dashboard/lidom-air.json"))
    args = parser.parse_args()
    norms = air_norms(pd.read_parquet(args.data / f"lidom_game_air_{args.season}.parquet"))
    args.out.write_text(json.dumps(norms, ensure_ascii=False, separators=(",", ":")) + "\n",
                        encoding="utf-8")
    print(f"{args.out}: {len(norms['games'])} games through {norms['through']}")


if __name__ == "__main__":
    main()
