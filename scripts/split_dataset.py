import pandas as pd

INPUT_FILE = "data/covtype.csv"
SEED = 42

df = pd.read_csv(INPUT_FILE)

# Shuffle reproducibly
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

# Split into three approximately equal DataFrames
n = len(df)

first_split = n // 3
second_split = 2 * n // 3

master_df = df.iloc[:first_split].copy()
worker1_df = df.iloc[first_split:second_split].copy()
worker2_df = df.iloc[second_split:].copy()

# Save each portion
master_df.to_csv("data/covtype_master.csv", index=False)
worker1_df.to_csv("data/covtype_worker1.csv", index=False)
worker2_df.to_csv("data/covtype_worker2.csv", index=False)

print("Original:", len(df))
print("Master:", len(master_df))
print("Worker 1:", len(worker1_df))
print("Worker 2:", len(worker2_df))
print("Total:", len(master_df) + len(worker1_df) + len(worker2_df))
