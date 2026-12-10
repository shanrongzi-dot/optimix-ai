#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import mlflow

from data import load_data, prepare_data
from model import train_model, save_model
from evaluation import predict_and_evaluate, print_model_summary
from optimization import optimize_budget

print("All modules imported successfully!")


# In[3]:


# Load data directly from CSV
media, extra, target, costs = load_data()

print("Media data shape:", media.shape)
print("Extra features shape:", extra.shape)
print("Target shape:", target.shape)
print("Media costs shape:", costs.shape)


# In[4]:


prepared_data = prepare_data(
    media_data=media,
    extra_features=extra,
    target=target,
    costs=costs,
    test_fraction=0.10
)

print("Training media:", prepared_data["media_train"].shape)
print("Testing media:", prepared_data["media_test"].shape)

print("Training target:", prepared_data["target_train"].shape)
print("Testing target:", prepared_data["target_test"].shape)


# In[5]:


with mlflow.start_run():
    mmm = train_model(
        prepared_data,
        number_warmup=1000,
        number_samples=1000,
        number_chains=2
    )

    print("Model training completed!")

    results = predict_and_evaluate(
        model=mmm,
        prepared_data=prepared_data
    )


# In[7]:


optimal_budget = optimize_budget(
    model=mmm,
    prepared_data=prepared_data,
    budget=40,
    prices=[0.1, 0.11, 0.12]
)

print("Optimal budget:", optimal_budget)


# In[ ]:




