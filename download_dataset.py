"""
Download Heart Disease Dataset
This script downloads the heart disease dataset from a reliable source.

Author: Senior ML Engineer
Date: 2024
"""

import os
import pandas as pd
import urllib.request
import ssl

def download_dataset():
    """Download the heart disease dataset."""
    
    print("="*80)
    print("HEART DISEASE DATASET DOWNLOADER")
    print("="*80)
    
    # Create data directory if it doesn't exist
    data_dir = 'data'
    os.makedirs(data_dir, exist_ok=True)
    print(f"\n✓ Data directory created/verified: {data_dir}/")
    
    # Dataset URL (UCI ML Repository mirror)
    dataset_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    
    # Column names for the dataset
    column_names = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]
    
    output_path = os.path.join(data_dir, 'heart.csv')
    
    try:
        print(f"\n→ Downloading dataset from UCI ML Repository...")
        print(f"   URL: {dataset_url}")
        
        # Create SSL context to handle certificates
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE
        
        # Download the data
        with urllib.request.urlopen(dataset_url, context=ssl_context) as response:
            data_content = response.read().decode('utf-8')
        
        # Parse the data
        lines = data_content.strip().split('\n')
        data_rows = []
        
        for line in lines:
            # Replace '?' with NaN
            row = line.replace('?', 'NaN').split(',')
            if len(row) == 14:  # Valid row
                data_rows.append(row)
        
        # Create DataFrame
        df = pd.DataFrame(data_rows, columns=column_names)
        
        # Convert to numeric
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Clean target variable (convert to binary: 0 = no disease, 1-4 = disease)
        df['target'] = (df['target'] > 0).astype(int)
        
        # Remove rows with missing values
        df = df.dropna()
        
        # Save to CSV
        df.to_csv(output_path, index=False)
        
        print(f"\n✓ Dataset downloaded successfully!")
        print(f"✓ Saved to: {output_path}")
        print(f"✓ Dataset shape: {df.shape}")
        print(f"✓ Samples: {len(df)}")
        print(f"✓ Features: {len(df.columns) - 1}")
        
        # Display sample
        print(f"\nFirst 5 rows:")
        print("-" * 80)
        print(df.head())
        
        print("\n" + "="*80)
        print("DOWNLOAD COMPLETED SUCCESSFULLY!")
        print("="*80)
        print(f"\nYou can now run: python main.py")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error downloading dataset: {str(e)}")
        print("\n" + "="*80)
        print("ALTERNATIVE DOWNLOAD OPTIONS")
        print("="*80)
        print("\nOption 1: Download from Kaggle")
        print("   URL: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset")
        print("   File: heart.csv")
        print("   Place in: data/heart.csv")
        
        print("\nOption 2: Use sample data (for testing)")
        print("   Run: python download_dataset.py --create-sample")
        
        print("\nOption 3: Manual download from UCI")
        print("   URL: https://archive.ics.uci.edu/ml/datasets/heart+Disease")
        
        return False


def create_sample_dataset():
    """Create a sample dataset for testing purposes."""
    
    print("="*80)
    print("CREATING SAMPLE DATASET")
    print("="*80)
    
    # Create data directory
    data_dir = 'data'
    os.makedirs(data_dir, exist_ok=True)
    
    # Generate sample data
    import numpy as np
    np.random.seed(42)
    
    n_samples = 303
    
    data = {
        'age': np.random.randint(29, 78, n_samples),
        'sex': np.random.randint(0, 2, n_samples),
        'cp': np.random.randint(0, 4, n_samples),
        'trestbps': np.random.randint(94, 201, n_samples),
        'chol': np.random.randint(126, 565, n_samples),
        'fbs': np.random.randint(0, 2, n_samples),
        'restecg': np.random.randint(0, 3, n_samples),
        'thalach': np.random.randint(71, 203, n_samples),
        'exang': np.random.randint(0, 2, n_samples),
        'oldpeak': np.random.uniform(0, 6.2, n_samples).round(1),
        'slope': np.random.randint(0, 3, n_samples),
        'ca': np.random.randint(0, 4, n_samples),
        'thal': np.random.randint(0, 4, n_samples),
        'target': np.random.randint(0, 2, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    output_path = os.path.join(data_dir, 'heart.csv')
    df.to_csv(output_path, index=False)
    
    print(f"\n✓ Sample dataset created!")
    print(f"✓ Saved to: {output_path}")
    print(f"✓ Samples: {len(df)}")
    print(f"✓ Features: {len(df.columns) - 1}")
    
    print("\n⚠️  Note: This is synthetic data for testing only!")
    print("   For real analysis, download the actual dataset.")
    
    print("\n" + "="*80)
    print("You can now run: python main.py")
    print("="*80)
    
    return True


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--create-sample':
        create_sample_dataset()
    else:
        success = download_dataset()
        
        if not success:
            print("\nWould you like to create a sample dataset for testing? (y/n): ", end='')
            response = input().lower()
            if response == 'y':
                create_sample_dataset()
