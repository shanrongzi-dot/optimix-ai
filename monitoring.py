#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import pickle

import psycopg2

from data import load_data, prepare_data

# In[5]:


media, extra, target, costs = load_data()
prepared_data = prepare_data(
    media_data=media,
    extra_features=extra,
    target=target,
    costs=costs,
    test_fraction=0.10,
)
mmm = pickle.load(open("mmm_model.pkl", "rb"))
media_effect_hat, roi_hat = mmm.get_posterior_metrics(
    target_scaler=prepared_data["target_scaler"],
    cost_scaler=prepared_data["cost_scaler"],
)


# In[7]:


conn = psycopg2.connect(os.environ["NEON_URL"])
cur = conn.cursor()
for ch, roi, contrib, spend in zip(
    ["channel_1", "channel_2", "channel_3"],
    roi_hat.mean(axis=0),
    media_effect_hat.mean(axis=0),
    costs,
):
    roi_value = float(roi) if spend > 0 else None
    cur.execute(
        "INSERT INTO model_metrics (ts, channel, roi, contribution, spend) VALUES (now(), %s, %s, %s, %s)",
        (ch, roi_value, float(contrib), float(spend)),
    )
conn.commit()
cur.close()
conn.close()
print("done", roi_hat.mean(axis=0))


# In[ ]:
