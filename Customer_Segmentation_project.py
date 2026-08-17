import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. Create a simple sample dataset
data = {
    "Age": [25, 45, 22, 50, 30, 48],
    "Income_k": [30, 85, 28, 90, 60, 80],
    "Spending_Score": [80, 20, 75, 15, 50, 25],
}
df = pd.DataFrame(data)

# 2. Scale features so all numbers are on equal footing
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df)

# 3. Train K-Means model to create 2 clusters 
model = KMeans(n_clusters=2, random_state=42)
df["Cluster"] = model.fit_predict(scaled_features)

# 4. Print results 
print(df)