"""Synthetic checks for optional weather conversion."""
from importlib.util import find_spec
import unittest

import numpy as np
import pandas as pd

from pv_dispatch.weather import derive, reference


class WeatherTest(unittest.TestCase):
    def test_missing_weather_needs_no_kernel(self):
        frame = pd.DataFrame(dict(
            utc=pd.to_datetime(["2024-07-01 02:00"], utc=True), pv_lat=40.1, pv_lon=116.5,
            ghi=740, dhi=100, temp_c=np.nan, dew_c=17, wind_ms=1.3, pressure_hpa=988.4,
        ))
        result = derive(frame)
        self.assertEqual(result.wbgt_status.iloc[0], -99)
        self.assertTrue(result[["wbgt_c", "tnw_c", "tg_c"]].isna().all().all())

    @unittest.skipUnless(find_spec("lwbgt"), "requires lwbgt[numpy]")
    def test_reference_and_hourly_conversion(self):
        self.assertAlmostEqual(reference(), 32.502293, places=4)
        frame = pd.DataFrame(dict(
            utc=pd.to_datetime(["2024-07-01 02:00", "2024-07-01 03:00",
                                "2050-07-01 04:00", "2024-02-29 23:00"], utc=True),
            pv_lat=40.1, pv_lon=116.5, ghi=[740, 800, 820, 0], dhi=[100, 100, 110, 0],
            temp_c=[31, 30, 29, 12], dew_c=[17, 18, 18, 12.01],
            wind_ms=[1.3, -1, 1, 0], pressure_hpa=988.4,
        ))
        result = derive(frame)
        # Original 1.2.1 results, including a filtered row and an unsupported v1 year.
        np.testing.assert_array_equal(result.wbgt_status, [0, -99, -1, 0])
        np.testing.assert_allclose(result[["wbgt_c", "tnw_c", "tg_c"]], [
            [29.519348, 24.255793, 47.201469],
            [np.nan, np.nan, np.nan],
            [np.nan, np.nan, np.nan],
            [10.812501, 11.031366, 9.452723],
        ], rtol=0, atol=1e-4)
