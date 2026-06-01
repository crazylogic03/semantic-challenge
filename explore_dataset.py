import pandas as pd

query_file = "beaver-query/dw-00000-of-00001.parquet"
table_file = "beaver-table/dw-00000-of-00001 (1).parquet"

print("=" * 80)
print("QUERY DATASET")
print("=" * 80)

q = pd.read_parquet(query_file)

print("Rows:", len(q))
print("Columns:")
print(q.columns.tolist())

print("\nFirst Record:")
print(q.iloc[0].to_dict())

print("\n\n")

print("=" * 80)
print("TABLE DATASET")
print("=" * 80)

t = pd.read_parquet(table_file)

print("Rows:", len(t))
print("Columns:")
print(t.columns.tolist())

print("\nFirst Record:")
print(t.iloc[0].to_dict())