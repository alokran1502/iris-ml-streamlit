# -*- coding: utf-8 -*-
"""
Created on Tue Aug  5 14:18:18 2025

@author: alokr
"""

# model.py

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load the dataset
iris = load_iris()
X = iris.data
y = iris.target

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Save model
joblib.dump(model, 'iris_model.pkl')
