from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_friedman1
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.utils import set_random_seed

set_random_seed(42)

X, y = make_friedman1(n_samples=1000, n_features=10, noise=1.0, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_meta, y_train, y_meta = train_test_split(X_train, y_train, test_size=0.25, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_meta_s = scaler.transform(X_meta)
X_test_s = scaler.transform(X_test)

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)
dt_preds = dt.predict(X_test)

model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(1)
])
model.compile(optimizer=SGD(learning_rate=0.05), loss='mse')
model.fit(X_train_s, y_train, epochs=100, batch_size=32, shuffle=True, verbose=0)
lin_preds = model.predict(X_test_s, verbose=0).flatten()

meta_train = np.column_stack([
    rf.predict(X_meta),
    dt.predict(X_meta),
    model.predict(X_meta_s, verbose=0).flatten()
])
meta_model = LinearRegression()
meta_model.fit(meta_train, y_meta)

meta_test = np.column_stack([rf_preds, dt_preds, lin_preds])
stack_preds = meta_model.predict(meta_test)

print(f"[Mini-Batch SGD] Stacking R2: {r2_score(y_test, stack_preds):.4f}")
