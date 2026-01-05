import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import SVR
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

plt.style.use('default')

df = pd.read_csv("./economic-yield-with-additional-new-feature.csv")
df.head(5)

# data exploration
print("### Check data type")
df.info()
print("\n")
print("### Check total NaN value per feature")
df.isna().sum()

# sorting and parsing time used for split train and test data
df['month'] = pd.to_datetime(df['month'])
df = df.sort_values('month').reset_index(drop=True)

df[['month']].head()

# handling missing values (NaN)
# 1.) Impute logically feature
df[['LOS_avg', 'spending_average']] = (
  df[['LOS_avg', 'spending_average']]
  .interpolate(method='linear')
)

# 2.) drop problematic feature
df = df.drop(columns=['hotel_occupancy'])

# 3.) Mark NaN value on historical target
df[df['economic_yield'].isna()][['month', 'economic_yield']]

# 4.) split historical and future data based on date
cutoff_date = pd.to_datetime("2024-12-31")
df_history = df[df['month'] <= cutoff_date].copy()
df_future = df[df['month'] > cutoff_date].copy()

# 5.) clean target in historical data
df_history = df_history.dropna(subset=['economic_yield'])
df_train = df_history.copy()

print("### Total NaN values after handling")
df_train.isna().sum()

# Time-Based train and test split
# 1.) sort dataset by old month
df_train = df_train.sort_values('month').reset_index(drop=True)

# 2.) determine split index
split_ratio = 0.8
split_index = int(len(df_train) * split_ratio)

# 3.) Split feature and target
X = df_train.drop(columns=['month', 'economic_yield'])
y = df_train['economic_yield']

# 4.) Time-Based Train/Test Split
X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# make sure not overlap, train -> older month, test -> newer month
print("Train period :", df_train['month'].iloc[0], "to", df_train['month'].iloc[split_index-1])
print("Test period  :", df_train['month'].iloc[split_index], "to", df_train['month'].iloc[-1])

print("\nTrain size:", X_train.shape)
print("Test size :", X_test.shape)

assert X_train.index.max() < X_test.index.min()
assert X_train.shape[0] > X_test.shape[0]

# Scaling with standar scaler and minmax scaler
# 1.) scaling for X
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

# 2.) Scaling for y
scaler_y = MinMaxScaler()
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1))

pd.DataFrame(X_train_scaled, columns=X_train.columns).describe().loc[['mean', 'std']]

# Training SVR
svr = SVR(
  kernel='rbf',
  C=100,
  epsilon=0.1,
  gamma='scale'
)

# fit scaled eature and target for training
svr.fit(X_train_scaled, y_train_scaled.ravel())

# Predict scaled test data
y_pred_scaled = svr.predict(X_test_scaled)

# inverse scaling
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1))


mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MAE  : {mae:,.2f}")
print(f"RMSE : {rmse:,.2f}")
print(f"R²   : {r2:.4f}")