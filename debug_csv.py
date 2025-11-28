import pandas as pd

try:
    df = pd.read_csv("data/Serverless_Data.csv")
    print("Columns:", df.columns.tolist())
    print("First row:", df.iloc[0])
    print("Dtypes:", df.dtypes)
except Exception as e:
    print(e)
