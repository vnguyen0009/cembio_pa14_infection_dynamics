import pandas as pd
import os

def split_sample_id(sample_id):
    # Split the sample ID by underscore
    parts = sample_id.split('_')
    
    # First part is always worm_strain
    worm_strain = parts[0]
    
    # Second part is always condition_1
    condition_1 = parts[1]
    
    # For condition_2:
    # If there are 3 parts, use the last part
    # If there are 2 parts, use 'pa14'
    condition_2 = parts[2] if len(parts) == 3 else 'pa14'
    
    return pd.Series([worm_strain, condition_1, condition_2])

def process_data(input_file, output_file):
    # Read the input file
    df = pd.read_csv(input_file)
    
    # Split the sample column into three new columns
    df[['worm_strain', 'condition_1', 'condition_2']] = df['sample'].apply(split_sample_id)
    
    # Save the processed data
    df.to_csv(output_file, index=False)
    print(f"Processed data saved to {output_file}")

if __name__ == "__main__":
    # Define input and output paths
    input_file = "data/raw/2025-03-17_PA14_survival_OP50_CeMbio.csv"
    output_file = "data/processed/pa14_infection_dynamics_processed.csv"
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Process the data
    process_data(input_file, output_file) 