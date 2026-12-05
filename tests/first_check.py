import pandas as pd

file_path = "data/raw/traffic_sensor_log.csv"

df = pd.read_csv(file_path)

print(df.head())
print(df.shape)
print(df.columns)