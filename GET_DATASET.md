# How to Get the Heart Disease Dataset 📊

The project needs the heart disease dataset to run. Here are **multiple ways** to get it:

## ✅ Option 1: Automatic Download (Recommended)

Run the provided download script:

```bash
python download_dataset.py
```

This will:
- Download the dataset from UCI ML Repository
- Clean and format it properly
- Save it as `data/heart.csv`
- Ready to use immediately!

---

## 🧪 Option 2: Use Sample Data (Quick Testing)

For quick testing or if you can't download the real dataset:

```bash
python download_dataset.py --create-sample
```

⚠️ **Note**: This creates synthetic/random data for testing only. Not suitable for real analysis.

---

## 📥 Option 3: Manual Download from Kaggle (Easiest)

**Best option for real data!**

### Steps:
1. Go to: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
2. Click "Download" button (requires free Kaggle account)
3. Extract the downloaded `heart.csv`
4. Place it in the `data/` folder of this project

```
heart-disease-ml/
└── data/
    └── heart.csv  ← Place the file here
```

---

## 🔬 Option 4: Download from UCI Repository

### Direct Download:
1. Visit: https://archive.ics.uci.edu/ml/datasets/heart+Disease
2. Download: `processed.cleveland.data`
3. Rename to `heart.csv`
4. Place in `data/` folder

### Manual Processing Required:
The UCI file needs column names. Use this Python code:

```python
import pandas as pd

# Column names
columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
           'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']

# Read and process
df = pd.read_csv('processed.cleveland.data', names=columns, na_values='?')
df['target'] = (df['target'] > 0).astype(int)  # Convert to binary
df = df.dropna()  # Remove missing values
df.to_csv('data/heart.csv', index=False)
```

---

## 🌐 Option 5: Download Using wget/curl

### Using wget:
```bash
# Download
wget https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data

# Then process with Python (see Option 4)
```

### Using curl:
```bash
# Download
curl -O https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data

# Then process with Python (see Option 4)
```

---

## ✅ Verify Dataset

After downloading, verify the dataset is correct:

```bash
# Check if file exists
ls data/heart.csv

# View first few lines
head data/heart.csv

# Or use Python
python -c "import pandas as pd; df = pd.read_csv('data/heart.csv'); print(df.shape); print(df.head())"
```

### Expected Output:
- **Shape**: (303, 14) or similar
- **Columns**: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target
- **No missing values** (or very few)

---

## 📊 Dataset Specifications

### Expected Format:

| Column    | Type    | Range      | Description                  |
|-----------|---------|------------|------------------------------|
| age       | int     | 29-77      | Age in years                 |
| sex       | int     | 0-1        | Gender (0=F, 1=M)           |
| cp        | int     | 0-3        | Chest pain type             |
| trestbps  | int     | 94-200     | Resting blood pressure      |
| chol      | int     | 126-564    | Serum cholesterol           |
| fbs       | int     | 0-1        | Fasting blood sugar         |
| restecg   | int     | 0-2        | Resting ECG results         |
| thalach   | int     | 71-202     | Max heart rate              |
| exang     | int     | 0-1        | Exercise induced angina     |
| oldpeak   | float   | 0-6.2      | ST depression               |
| slope     | int     | 0-2        | ST segment slope            |
| ca        | int     | 0-3        | Number of vessels           |
| thal      | int     | 0-3        | Thalassemia                 |
| **target**| **int** | **0-1**    | **Disease (0=No, 1=Yes)**  |

### Sample CSV Structure:
```csv
age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal,target
63,1,3,145,233,1,0,150,0,2.3,0,0,1,1
37,1,2,130,250,0,1,187,0,3.5,0,0,2,1
41,0,1,130,204,0,0,172,0,1.4,2,0,2,1
```

---

## 🔧 Troubleshooting

### Problem: "File not found"
**Solution**: Check file location
```bash
# Correct location
heart-disease-ml/data/heart.csv

# Check current location
pwd
ls data/
```

### Problem: "No such file or directory: data/"
**Solution**: Create the directory
```bash
mkdir -p data
```

### Problem: "Invalid data format"
**Solution**: Ensure CSV has proper headers
- First row should be column names
- No extra rows or spaces
- Proper comma separation

### Problem: Download script fails
**Solution**: 
1. Check internet connection
2. Try manual download (Option 3 - Kaggle)
3. Use sample data for testing (Option 2)

---

## 📝 Quick Reference

| Method | Time | Difficulty | Data Quality |
|--------|------|------------|--------------|
| Auto Download | 1 min | Easy | ⭐⭐⭐⭐⭐ |
| Sample Data | 30 sec | Very Easy | ⭐⭐ (Testing only) |
| Kaggle | 2 min | Easy | ⭐⭐⭐⭐⭐ |
| UCI Manual | 5 min | Medium | ⭐⭐⭐⭐⭐ |
| wget/curl | 3 min | Medium | ⭐⭐⭐⭐⭐ |

---

## ✅ After Getting the Dataset

Once you have `data/heart.csv`:

```bash
# Run the complete pipeline
python main.py

# Or quick test without tuning
python main.py --no-tune

# Launch web app
streamlit run app/app.py
```

---

## 💡 Pro Tips

1. **For Testing**: Use sample data (`--create-sample`)
2. **For Learning**: Download real data from Kaggle
3. **For Research**: Get original UCI data

4. **Backup**: Keep a copy of the dataset
5. **Version Control**: Don't commit large datasets to git

---

## 🆘 Still Having Issues?

### Quick Fixes:
```bash
# 1. Check Python installation
python --version

# 2. Check pandas installation
pip install pandas

# 3. Create sample data
python download_dataset.py --create-sample

# 4. Verify it works
python main.py --no-tune
```

### Alternative Sources:
- **GitHub**: Search "heart disease dataset CSV"
- **Google Dataset Search**: Search "UCI heart disease"
- **Research Papers**: Often include dataset links

---

## 📧 Need Help?

If you still can't get the dataset:
1. Use the sample data for now: `python download_dataset.py --create-sample`
2. Check the troubleshooting section above
3. Review the error messages carefully

---

**Remember**: Once you have `data/heart.csv`, you're ready to go! 🚀

```bash
python main.py  # That's it!
```
