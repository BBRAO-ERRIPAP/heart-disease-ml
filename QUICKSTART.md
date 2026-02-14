# Quick Start Guide 🚀

Get up and running with the Heart Disease Prediction project in minutes!

## Prerequisites
- Python 3.8+
- pip package manager
- Heart disease dataset (`heart.csv`)

## Installation (5 minutes)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset
Place `heart.csv` in the `data/` directory:
```
heart-disease-ml/
└── data/
    └── heart.csv
```

## Usage

### Option 1: Complete Pipeline (Recommended for First Run)
```bash
python main.py
```

**This will:**
- ✅ Load and preprocess data
- ✅ Train 4 ML models
- ✅ Perform hyperparameter tuning
- ✅ Evaluate all models
- ✅ Save the best model
- ✅ Generate visualizations

**Time:** ~5-10 minutes (depending on your machine)

### Option 2: Quick Training (Skip Hyperparameter Tuning)
```bash
python main.py --no-tune
```

**Time:** ~30 seconds

### Option 3: Launch Web Application
```bash
streamlit run app/app.py
```

**Access:** Open browser at `http://localhost:8501`

## Expected Output

### Console Output
```
================================================================================
 HEART DISEASE PREDICTION ML PIPELINE
================================================================================

STEP 1: DATA PREPROCESSING
================================================================================
✓ Data loaded successfully
✓ Dataset shape: (303, 14)
✓ Missing values handled
✓ Features encoded and scaled

STEP 2: MODEL TRAINING
================================================================================
✓ Logistic Regression trained
✓ Decision Tree trained
✓ Random Forest trained
✓ Neural Network trained

STEP 3: MODEL EVALUATION
================================================================================
Model Comparison:
                    accuracy  precision  recall  f1_score  roc_auc
Random Forest         0.8689     0.8824   0.8571    0.8696   0.9312
Neural Network        0.8525     0.8667   0.8393    0.8528   0.9156
Logistic Regression   0.8361     0.8500   0.8214    0.8355   0.9021
Decision Tree         0.7869     0.8000   0.7857    0.7928   0.8456

STEP 4: SAVING BEST MODEL
================================================================================
✓ Best Model: Random Forest
✓ Model saved: models/best_model.pkl
```

### Generated Files
```
models/
├── best_model.pkl              # Trained model
├── model_metadata.json         # Model information
└── visualizations/             # Charts and plots
    ├── confusion_matrix.png
    ├── roc_curve.png
    ├── pr_curve.png
    └── model_comparison.png
```

## Web Application Features

1. **Patient Input Form**
   - Enter 13 medical features
   - Real-time validation

2. **Prediction Results**
   - Binary prediction (Disease/No Disease)
   - Probability score
   - Risk level assessment
   - Visual gauge chart

3. **Model Information**
   - Feature importance
   - Model metrics
   - Performance charts

## Common Commands

### Training
```bash
# Full pipeline with tuning
python main.py --mode full

# Training only (no evaluation)
python main.py --mode train

# Custom test size
python main.py --test-size 0.3
```

### Evaluation
```bash
# Evaluate saved model
python main.py --mode evaluate
```

### Web App
```bash
# Launch Streamlit app
streamlit run app/app.py

# Launch on specific port
streamlit run app/app.py --server.port 8080
```

## Jupyter Notebook

For exploratory data analysis:
```bash
jupyter notebook notebooks/EDA.ipynb
```

## Troubleshooting

### Issue: Import Errors
```bash
# Solution: Install dependencies
pip install -r requirements.txt
```

### Issue: Dataset Not Found
```bash
# Solution: Check file location
ls data/heart.csv

# If missing, download from:
# https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
```

### Issue: Port Already in Use (Streamlit)
```bash
# Solution: Use different port
streamlit run app/app.py --server.port 8502
```

### Issue: Low Accuracy
```bash
# Solution: Enable hyperparameter tuning
python main.py  # Remove --no-tune flag
```

## Next Steps

1. ✅ **Run the pipeline** - `python main.py`
2. ✅ **Check results** - View `models/visualizations/`
3. ✅ **Try web app** - `streamlit run app/app.py`
4. ✅ **Explore data** - Open `notebooks/EDA.ipynb`
5. ✅ **Customize models** - Edit `src/model.py`

## Performance Tips

### Faster Training
```bash
# Skip hyperparameter tuning
python main.py --no-tune
```

### Better Accuracy
```bash
# Enable all optimizations (default)
python main.py
```

### Save Time on Re-runs
The best model is saved in `models/best_model.pkl`. You can:
- Skip training and just evaluate
- Use the saved model in the web app
- Load the model in your own scripts

## File Structure Reference

```
src/
├── data_preprocessing.py  # Data loading & cleaning
├── model.py              # ML models & training
├── train.py              # Training pipeline
├── evaluate.py           # Model evaluation
└── utils.py              # Helper functions

app/
└── app.py               # Streamlit web interface

main.py                  # Entry point
```

## Getting Help

- 📖 **Full Documentation**: See `README.md`
- 💻 **Code Examples**: Check `notebooks/EDA.ipynb`
- 🐛 **Issues**: Check troubleshooting section above
- 📧 **Contact**: your.email@example.com

## What's Next?

After completing the quick start:

1. **Customize the Pipeline**
   - Modify hyperparameters in `src/model.py`
   - Add new models
   - Change preprocessing steps

2. **Improve the Model**
   - Feature engineering
   - Try different algorithms
   - Ensemble methods

3. **Deploy to Production**
   - Containerize with Docker
   - Deploy to cloud (AWS, GCP, Azure)
   - Set up CI/CD pipeline

4. **Extend Functionality**
   - Add batch prediction
   - Create REST API
   - Build mobile app

---

**Ready to start? Run:**
```bash
python main.py
```

**Good luck! 🎉**
