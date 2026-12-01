"""Fictitious weather and PM series for an offline software demonstration."""
import pandas as pd

from .replay import HOURS


def synthetic_cases():
    issue = pd.Timestamp("2000-01-01T16:00:00Z")
    return pd.DataFrame([
        dict(case_id=f"example_{number}", event="synthetic", support=f"site_{number}",
             province="synthetic", role="development", issue_utc=issue, eligible_29h=True,
             utc=issue + pd.Timedelta(hours=int(hour)), pm25=15.0 + number,
             pm10=45.0 + 2 * number, poa_wm2=750.0 if 11 <= hour % 24 < 16 else 100.0,
             solar_elevation_deg=35.0 if 6 <= hour % 24 < 18 else -5.0, wbgt_c=21.0,
             wind_ms=2.0, clear_poa=800.0 if 6 <= hour % 24 < 18 else 0.0)
        for number in (1, 2) for hour in HOURS
    ])
