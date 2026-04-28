import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("Unemployment_in_India.csv")

# Clean data
df.columns = df.columns.str.strip()
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
df = df.dropna()

# Trend over time
plt.figure()
sns.lineplot(x='Date', y='Estimated Unemployment Rate (%)', data=df)
plt.title("Unemployment Over Time")
plt.xticks(rotation=45)
plt.show()

# State-wise
plt.figure()
sns.barplot(x='Estimated Unemployment Rate (%)', y='Region', data=df)
plt.title("State-wise Unemployment")
plt.show()

# COVID analysis
covid = df[df['Date'].dt.year == 2020]

plt.figure()
sns.lineplot(x='Date', y='Estimated Unemployment Rate (%)', data=covid)
plt.title("COVID Impact (2020)")
plt.xticks(rotation=45)
plt.show()