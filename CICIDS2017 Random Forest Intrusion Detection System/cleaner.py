import pandas as pd
import numpy as np

def preprocess_cicids2017(file_path, output_path, sample_size=100000):
    print("1. Loading CICIDS2017 dataset...")
    # Read Dataset
    df = pd.read_csv(file_path)
    
    # whitespace
    df.columns = df.columns.str.strip()
    print(f"Original shape: {df.shape}")

    print(f"2. Extracting a random subset of {sample_size} rows...")
    # Random_state ensures reproducibility for the group's demo
    df = df.sample(n=sample_size, random_state=42)

    print("3. Cleaning missing, null, and infinite entries...")
    # Convert infinite values to NaN, then drop all rows with NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    print(f"Shape after cleaning: {df.shape}")

    print("4. Converting labels to binary (BENIGN = 0, Attack = 1)...")
    # Ensure no hidden spaces in the labels
    df['Label'] = df['Label'].astype(str).str.strip()
    
    # Map BENIGN to 0, and any type of attack to 1
    df['Binary_Label'] = df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)
    
    # Drop the original multiclass label column to prevent data leakage
    df.drop(columns=['Label'], inplace=True)

    print("5. Removing non-numeric metadata identifiers...")
    # useless
    columns_to_drop = [
        'Flow ID', 'Source IP', 'Source Port', 
        'Destination IP', 'Destination Port', 
        'Protocol', 'Timestamp'
    ]
    df.drop(columns=columns_to_drop, inplace=True, errors='ignore')

    print("6. Dropping duplicate rows...")
    before_rows = len(df)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"Dropped {before_rows - len(df)} duplicate rows.")
    print(f"Shape after row deduplication: {df.shape}")

    print("7. Dropping redundant columns...")
    # 7a. constant values
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) == 1]
    if constant_cols:
        print(f"Dropping {len(constant_cols)} constant columns...")
        df.drop(columns=constant_cols, inplace=True)

    # 7b. duplicate columns
    duplicate_cols = df.columns[df.T.duplicated()].tolist()
    if duplicate_cols:
        print(f"Dropping {len(duplicate_cols)} duplicate columns...")
        df.drop(columns=duplicate_cols, inplace=True)
    # -------------------------------

    print("8. Exporting cleaned binary dataset...")
    df.to_csv(output_path, index=False)
    print(f"Success! Cleaned data saved to {output_path}")

# --- Execution ---
# Update these paths based on where you store the data locally
INPUT_FILE = 'Wednesday-workingHours.pcap_ISCX.csv' 
OUTPUT_FILE = 'cleaned_cicids2017_binary_subset.csv'

# You can adjust the sample_size here if you want a larger or smaller dataset for the demo
preprocess_cicids2017(INPUT_FILE, OUTPUT_FILE, sample_size=100000)