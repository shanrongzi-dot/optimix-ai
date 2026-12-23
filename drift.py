import os

import pandas as pd
import psycopg2

ref = pd.read_csv("data/mmm_data.csv")
cur = pd.read_csv("data/current_month.csv")
cols = ["channel_1", "channel_2", "channel_3", "extra_1", "extra_2"]

conn = psycopg2.connect(os.environ["NEON_URL"])
dbcur = conn.cursor()
dbcur.execute("""
CREATE TABLE IF NOT EXISTS drift_metrics (
    ts timestamptz DEFAULT now(),
    feature text,
    ref_mean float,
    cur_mean float,
    ratio float,
    ref_max float,
    cur_max float,
    zero_share_ref float,
    zero_share_cur float,
    drift_flag text
)
""")

for col in cols:
    ref_mean = float(ref[col].mean())
    cur_mean = float(cur[col].mean())
    ratio = cur_mean / ref_mean if ref_mean != 0 else None
    ref_max = float(ref[col].max())
    cur_max = float(cur[col].max())
    zero_ref = float((ref[col] == 0).mean())
    zero_cur = float((cur[col] == 0).mean())

    if zero_cur == 1 and zero_ref < 0.5:
        flag = "channel_went_dark"
    elif cur_max > ref_max:
        flag = "extrapolation"
    elif ratio is not None and (ratio < 0.5 or ratio > 1.5):
        flag = "seasonal_deviation"
    else:
        flag = "ok"

    dbcur.execute(
        """
        INSERT INTO drift_metrics
        (feature, ref_mean, cur_mean, ratio, ref_max, cur_max,
         zero_share_ref, zero_share_cur, drift_flag)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (col, ref_mean, cur_mean, ratio, ref_max, cur_max, zero_ref, zero_cur, flag),
    )
    print(col, round(ratio, 3), flag)

conn.commit()
dbcur.close()
conn.close()
print("done")
