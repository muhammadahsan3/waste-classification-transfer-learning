# ♻️ Waste Classification using Transfer Learning (VGG16)

Automated waste sorting system that classifies images into **Organic (O)** or **Recyclable (R)** categories using transfer learning and fine-tuning on a pre-trained VGG16 convolutional neural network.

## 🧠 Problem

Manual waste sorting is labor-intensive and error-prone, leading to contamination of recyclable materials. This project builds an image classifier that can automatically distinguish organic waste from recyclable waste — a step toward scalable, automated waste sorting.

## 🏗️ Approach

1. **Feature Extraction** — Loaded VGG16 pre-trained on ImageNet, froze all convolutional layers, and trained a custom dense classification head on top.
2. **Fine-Tuning** — Unfroze the top convolutional block of VGG16 and continued training at a lower learning rate to adapt the learned features to the waste dataset.
3. **Data Augmentation** — Applied width/height shifts and horizontal flips during training to improve generalization on a relatively small dataset.
4. **Evaluation** — Compared both models on a held-out test set using precision, recall, F1-score, and accuracy.

**Architecture (classification head):**
```
VGG16 (frozen / partially unfrozen) → Flatten → Dense(512, ReLU) → Dropout(0.3)
→ Dense(512, ReLU) → Dropout(0.3) → Dense(1, Sigmoid)
```

## 📊 Results

| Model | Test Accuracy | Precision (avg) | Recall (avg) | F1-score (avg) |
|---|---|---|---|---|
| Feature Extraction (frozen VGG16) | 76% | 0.76 | 0.76 | 0.76 |
| Fine-Tuned VGG16 | **79%** | 0.80 | 0.79 | 0.79 |

Fine-tuning improved overall accuracy and notably boosted recall on the **Organic** class (0.78 → 0.90), at a moderate trade-off in **Recyclable** recall — useful context if optimizing for catching organic contamination specifically.

## 🛠️ Tech Stack

- Python, TensorFlow / Keras
- VGG16 (ImageNet weights) for transfer learning
- NumPy, Matplotlib, Scikit-learn
- Jupyter Notebook

## 📁 Dataset

A reduced (~1,200 image) subset of an organic-vs-recyclable waste image dataset, split into train/validation/test sets. *(Dataset sourced via IBM Skills Network as part of the IBM AI Engineering / AI Professional Certificate coursework on Coursera.)*

## 🚀 How to Run

```bash
git clone https://github.com/<your-username>/waste-classification-transfer-learning.git
cd waste-classification-transfer-learning
pip install -r requirements.txt
jupyter notebook notebooks/waste_classification_transfer_learning.ipynb
```

## 🔭 Possible Extensions

- Deploy as an interactive demo (Streamlit/Gradio) for live image upload + prediction
- Compare against other backbones (ResNet50, MobileNetV2, EfficientNet) for accuracy/speed trade-offs
- Expand beyond binary classification to specific waste sub-categories (plastic, paper, metal, glass, etc.)
- Add a confusion matrix and Grad-CAM visualizations to interpret what the model focuses on

## 👤 Author

Muhammad Ahsan — CS undergraduate, FAST-NUCES Karachi
[LinkedIn] · [GitHub] · [Fiverr/Upwork — coming soon]
