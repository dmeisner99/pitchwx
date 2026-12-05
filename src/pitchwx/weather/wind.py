"""Wind relative to the field.

Observations give the direction the wind blows FROM, in degrees true, and
speed (converted to mph in weather/observations.py). A ballpark's orientation
is the compass bearing from home plate to center field. Combining the two
splits the wind into:

- out_mph:   positive = blowing out toward center field, negative = blowing in
- cross_mph: positive = blowing toward the right-field side (as seen from home
             plate), negative = toward the left-field side
- pitch_axis_mph: component along the pitch path (mound -> plate). Positive =
             tailwind for the pitch. This is just -out_mph, since the pitch
             travels roughly from center field toward home plate.
"""

from __future__ import annotations

import numpy as np

KNOTS_TO_MPH = 1.15078


def field_components(wind_from_deg, speed_mph, cf_bearing_deg):
    """Return (out_mph, cross_mph, pitch_axis_mph) for each observation.

    Calm or variable winds (missing direction) yield zeros.
    """
    wind_from = np.asarray(wind_from_deg, dtype=float)
    speed_mph = np.asarray(speed_mph, dtype=float)
    toward = np.deg2rad((wind_from + 180.0) % 360.0)
    bearing = np.deg2rad(np.asarray(cf_bearing_deg, dtype=float))
    rel = toward - bearing
    out = speed_mph * np.cos(rel)
    cross = speed_mph * np.sin(rel)
    calm = ~np.isfinite(wind_from) | (speed_mph == 0)
    out = np.where(calm, 0.0, out)
    cross = np.where(calm, 0.0, cross)
    return out, cross, -out
