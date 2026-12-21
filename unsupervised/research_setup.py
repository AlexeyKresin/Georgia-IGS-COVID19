"""Shared reproducible initialization for Georgia IGS research notebooks."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

DATA_DIR = Path.cwd()
FILES = {2019: DATA_DIR / "IGS_2019_State_Select6V.xlsx", 2021: DATA_DIR / "IGS_2021_State_Select6V.xlsx"}
KEY = "Census Tract FIPS code"
missing = [str(p) for p in FILES.values() if not p.is_file()]
if missing:
    raise FileNotFoundError("Place both original Excel workbooks alongside the notebooks: " + ", ".join(missing))
data = {}
for year, path in FILES.items():
    df = pd.read_excel(path, sheet_name="Compared to State", header=1, dtype={KEY: "string"}, na_values=["N/A", "NA", ""], engine="openpyxl")
    df = df.dropna(how="all")
    df.columns = df.columns.astype(str).str.strip()
    df["State"] = df["State"].astype("string").str.strip()
    ga = df.loc[df["State"].eq("Georgia")].copy()
    ga[KEY] = ga[KEY].astype("string").str.strip()
    data[year] = ga
indicator_features = ["Affordable Housing Score", "Internet Access Score", "Travel Time to Work Score", "New Businesses Score", "Spend Growth Score", "Labor Market Engagement Index Score", "Personal Income Score", "Early Education Enrollment Score", "Health Insurance Coverage Score"]
features_7 = [f for f in indicator_features if f not in ["Early Education Enrollment Score", "Spend Growth Score"]]
feature_sets = {"9 indicators": indicator_features, "8 indicators (no Early Education)": [f for f in indicator_features if f != "Early Education Enrollment Score"], "7 indicators (no Early Education or Spend Growth)": features_7}
key = KEY
df19, df21 = data[2019].set_index(KEY), data[2021].set_index(KEY)
matched_ids = df19.index.intersection(df21.index)
complete_both = df19.loc[matched_ids, features_7].notna().all(axis=1) & df21.loc[matched_ids, features_7].notna().all(axis=1)
selected_ids = complete_both[complete_both].index
X_2019, X_2021 = df19.loc[selected_ids, features_7].copy(), df21.loc[selected_ids, features_7].copy()
X19, X21 = X_2019[features_7].copy(), X_2021[features_7].copy()
X_pooled = pd.concat([X19, X21], ignore_index=True)
scaler = StandardScaler().fit(X_pooled)
X19_scaled = pd.DataFrame(scaler.transform(X19), index=X19.index, columns=features_7)
X21_scaled = pd.DataFrame(scaler.transform(X21), index=X21.index, columns=features_7)
X_cluster = pd.concat([X19_scaled, X21_scaled], ignore_index=True)
model_k2 = KMeans(n_clusters=2, random_state=42, n_init=20).fit(X_cluster)
model_k3 = KMeans(n_clusters=3, random_state=42, n_init=20).fit(X_cluster)
model_k4 = KMeans(n_clusters=4, random_state=42, n_init=20).fit(X_cluster)
labels_k2, labels_k3, labels_k4 = model_k2.labels_, model_k3.labels_, model_k4.labels_
labels_2019 = pd.Series(model_k2.predict(X19_scaled), index=X19_scaled.index, name="Cluster_2019")
labels_2021 = pd.Series(model_k2.predict(X21_scaled), index=X21_scaled.index, name="Cluster_2021")
transitions = pd.concat([labels_2019, labels_2021], axis=1)
labels3_2019 = pd.Series(model_k3.predict(X19_scaled), index=X19_scaled.index, name="Cluster_2019")
labels3_2021 = pd.Series(model_k3.predict(X21_scaled), index=X21_scaled.index, name="Cluster_2021")
transitions_k3 = pd.concat([labels3_2019, labels3_2021], axis=1)
features_6 = [f for f in features_7 if f != "New Businesses Score"]
tract_ids = X19.index
n = len(tract_ids)
scaler_6 = StandardScaler()
X6_raw = pd.concat([X19.loc[tract_ids, features_6], X21.loc[tract_ids, features_6]], ignore_index=True)
X6_scaled = scaler_6.fit_transform(X6_raw)
model6_k3 = KMeans(n_clusters=3, random_state=42, n_init=20).fit(X6_scaled)
labels6_k3 = model6_k3.labels_
