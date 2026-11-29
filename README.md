# 📧 Spam Email Classification System

A machine learning system that classifies emails as **Spam** or **Ham** (legitimate). It has a modular pipeline for training and inference, and a Streamlit web app for real-time predictions and batch processing.

## 📸 Screenshot

**Spam detected, with confidence score and trigger words**

![Spam Email Detection](spam_detection.png)

## 🚀 Key Features

- **Modular ML Pipeline**: separate data ingestion, transformation, model training and prediction.
- **Model Comparison**: SVM, Logistic Regression, Decision Tree and Random Forest compared with 5-fold cross-validation and Grid Search.
- **Real-Time Prediction**: paste an email and get Spam/Ham with a confidence score.
- **Explainability**: highlights the trigger words and symbols that pushed the message towards spam or ham.
- **MBOX Batch Processing**: classify whole `.mbox` email archives and export results to CSV.
- **Detailed Metrics**: Accuracy, Precision, Recall and F1-Score logged for every experiment.

## 🛠️ Tech Stack

- **Language**: Python 3.10+
- **ML**: Scikit-learn
- **Data Processing**: Pandas, NumPy, BeautifulSoup4
- **Frontend**: Streamlit
- **Environment**: `uv` (recommended) or `pip`

## 📊 Dataset

Trained on the public [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms-spam-collection) from the UCI Machine Learning Repository. Each row has a `Category` (ham/spam) and a `Message`.

## 📈 Model Performance

Models are compared with 5-fold cross-validation, and the best one is saved and used for inference.

| Metric | Score |
|--------|-------|
| Best Model | SVM (linear kernel, C=10) |
| Accuracy | 97.91% |
| Precision | 97.89% |
| Recall | 97.91% |
| F1-Score | 97.86% |
| Cross-Validation Score | 98.92% |

Full results are in `outputs/<timestamp>/observations/`.

## 📂 Project Structure

```
├── app.py                    # Streamlit web application
├── requirements.txt          # Dependencies
├── pyproject.toml / uv.lock  # uv project files
├── Notebook Experiments/     # Exploration notebook
├── assets/                   # README screenshots
├── data/dataset/             # Dataset
├── outputs/                  # Trained model, vectorizer, metrics
└── src/
    ├── components/           # Ingestion, transformation, model training
    ├── pipeline/             # Training and prediction pipelines
    ├── config/               # Configuration and parameters
    └── utils/                # Logging, state and helper functions
```

## ⚡ Installation

```bash
git clone https://github.com/shivamraut747-ux/Spam-Email-Detection.git
cd Spam-Email-Detection
python -m venv .venv
.venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 🖥️ Usage

### Run the web app

```bash
streamlit run app.py
```

- **Single Email tab**: paste email text to get a prediction, confidence score and trigger words.
- **Batch Processing tab**: upload an `.mbox` file and download the results as CSV.

### Retrain the model

1. Put your dataset at `data/dataset/dataset.csv` (columns: `Category`, `Message`).
2. Run:

```bash
python -m src.pipeline.training_pipeline
```

3. Artifacts are saved in `outputs/`. If the model or vectorizer paths change, update `src/config/config.py`.

## ⚙️ Configuration

Edit `src/config/config.py` to change Grid Search hyperparameters, input/output paths and training settings such as the number of cross-validation folds.

## 🤝 Contributing

1. Fork the project
2. Create a branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m "Add some AmazingFeature"`)
4. Push the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.
