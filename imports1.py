import pandas as pd
df = pd.read_csv("data/creditcard.csv")
df.info()
df['Class'].value_counts(normalize=True)
df.describe()
import seaborn as sns; sns.histplot(df['Amount'], bins=100)

