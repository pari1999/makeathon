import rasterio
import numpy as np
from pathlib import Path
from datetime import date, timedelta

_GLADS2_REF = date(2014, 12, 31)
glads_dir = Path("data/makeathon-challenge/labels/train/glads2")
months = []
for f in glads_dir.glob("*_alertDate.tif"):
    with rasterio.open(f) as src:
        arr = src.read(1)
        valid = arr[arr > 0].astype(int)
        for d in valid:
            dt = _GLADS2_REF + timedelta(days=d)
            if dt.year in [2021, 2022, 2023, 2024, 2025]:
                months.append(dt.month)

if months:
    months = np.array(months)
    import collections
    print("Month distribution:", collections.Counter(months).most_common())
