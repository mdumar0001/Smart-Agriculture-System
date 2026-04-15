import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import pickle

# dataset load
df = pd.read_csv("Crop_recommendation.csv")

# pseudo yield bana rahe hain (important)
df["yield"] = df["N"]*0.3 + df["P"]*0.2 + df["K"]*0.2 + df["rainfall"]*0.1

# input features
X = df[["N", "P", "K", "temperature", "rainfall"]]
y = df["yield"]

# model
model = RandomForestRegressor()
model.fit(X, y)

# save model
pickle.dump(model, open("yield_model.pkl", "wb"))

print("✅ Yield model ready")