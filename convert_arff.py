import arff
import pandas as pd
from pathlib import Path

# Enter the full path of your ARFF dataset
file_path = input("Enter ARFF file path: ").strip().strip('"')

# Read ARFF file
with open(file_path, "r", encoding="utf-8", errors="replace") as file:
    dataset = arff.load(file)

# Convert into a Pandas DataFrame
columns = [attribute[0] for attribute in dataset["attributes"]]
df = pd.DataFrame(dataset["data"], columns=columns)

# Save as CSV in the same folder
csv_path = Path(file_path).with_suffix(".csv")
df.to_csv(csv_path, index=False)

print("Conversion successful!")
print("CSV file saved at:", csv_path)
print(df.head())