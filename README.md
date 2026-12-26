# DeepFER: Facial Emotion Recognition Using Deep Learning

## Project Overview

DeepFER is a computer vision and deep learning project designed to classify facial expressions into seven emotion categories using Convolutional Neural Networks (CNNs) and Transfer Learning.

The project covers the complete deep learning workflow, including data understanding, exploratory data analysis, image preprocessing, model development, hyperparameter tuning, performance evaluation, model explainability, and prediction.

## Project Objectives

- Develop a deep learning system for facial expression classification.
- Analyze image characteristics and class distribution.
- Handle class imbalance using class weighting.
- Compare custom CNN and transfer learning architectures.
- Evaluate models using multiple classification metrics.
- Improve model interpretability using Grad-CAM.
- Save trained models for future inference.

## Emotion Categories

The model classifies facial images into seven categories:

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

## Dataset

The project uses a FER-2013-style facial expression dataset.

- Approximately 35,900 facial images
- Approximately 28,700 training images
- Approximately 7,200 validation images
- Image resolution: 48 × 48 pixels
- Grayscale images
- Seven emotion categories

The provided validation dataset is further divided into validation and test sets using stratified splitting.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| NumPy | Numerical computation |
| Pandas | Data manipulation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| TensorFlow | Deep learning |
| Keras | Model development |
| Scikit-learn | Preprocessing and evaluation |
| Pillow | Image processing |
| MobileNetV2 | Transfer learning |
| Grad-CAM | Model explainability |
| Google Colab | Model training |

## Project Workflow

1. Dataset Loading and Understanding
2. Data Quality Assessment
3. Exploratory Data Analysis (EDA)
4. Data Wrangling
5. Feature Engineering
6. Image Normalization
7. Data Augmentation
8. Class Imbalance Handling
9. Deep Learning Model Development
10. Hyperparameter Tuning
11. Model Evaluation and Comparison
12. Model Explainability using Grad-CAM
13. Model Saving and Inference

## Exploratory Data Analysis

The project includes 13 visualizations covering:

- Emotion class distribution
- Training and validation distribution
- Sample facial images
- Average faces for each emotion
- Pixel intensity distribution
- Image brightness analysis
- Class imbalance analysis
- Data augmentation
- Image dimension analysis
- Principal Component Analysis (PCA)
- Relationships between image statistics

The analysis highlights class imbalance, duplicate images, low image resolution, and visual similarities between emotion categories.

## Deep Learning Models

### Model 1: Baseline Custom CNN

A convolutional neural network developed from scratch using:

- Convolutional layers
- Batch normalization
- Max pooling
- Dropout regularization
- Dense layers
- Softmax activation

### Model 2: MobileNetV2 — Transfer Learning

A pretrained MobileNetV2 architecture with a frozen feature extraction backbone and a custom classification head.

Input images are resized and converted into three-channel images for compatibility with the pretrained model.

### Model 3: Fine-Tuned MobileNetV2

An extended transfer learning approach where selected pretrained layers are unfrozen and trained using a lower learning rate to adapt the model to the facial expression dataset.

## Model Performance

The following results are from the original project experiment:

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Baseline CNN | 51.2% | 0.456 | 0.530 | 0.450 |
| MobileNetV2 (Frozen) | 49.6% | 0.478 | 0.505 | 0.482 |
| MobileNetV2 (Fine-Tuned) | 45.3% | 0.431 | 0.495 | 0.430 |

### Best Performing Model

MobileNetV2 with a frozen backbone achieved the highest macro F1-score of 0.482.

Although the baseline CNN achieved higher overall accuracy, the frozen MobileNetV2 model demonstrated a better balance between precision and recall across emotion categories.

Macro F1-score was prioritized because the dataset contains significant class imbalance.

Results may vary when retraining the optimized notebook.

## Model Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to visualize the facial regions that contribute to model predictions.

It helps examine whether the model focuses on relevant facial features, such as the eyes and mouth.

## Google Colab Optimization

The notebook has been optimized to reduce memory consumption and improve training reliability.

Key improvements include:

- Batch-wise image resizing and preprocessing
- Memory-efficient TensorFlow data pipelines
- GPU-compatible training
- Automatic model checkpoints
- Training recovery support
- Persistent model storage in Google Drive
- Optional hyperparameter tuning

## Repository Structure

```text
DeepFER-Facial-Emotion-Recognition-Using-Deep-Learning/
│
├── DeepFER_Colab_RAM_Optimized.ipynb
├── deepfer_best_model.keras
├── label_mapping.json
└── README.md
```

## How to Run the Project

1. Download or clone this repository.
2. Open the Jupyter notebook in Google Colab.
3. Enable T4 GPU from Runtime > Change runtime type.
4. Upload the facial expression dataset ZIP to Google Drive.
5. Update the dataset ZIP path in the notebook.
6. Execute the notebook sequentially.
7. Train and evaluate the models.
8. Save or load the trained model for inference.

## Limitations

- Imbalanced emotion categories
- Low-resolution facial images
- Similar facial patterns across different expressions
- Duplicate images within the dataset
- Limited generalization to real-world environments

Facial expressions do not necessarily represent a person's actual emotional state. This project is intended for educational and research purposes.

## Future Improvements

- Collect more diverse and balanced training data.
- Remove duplicate images before dataset splitting.
- Experiment with advanced CNN architectures.
- Improve hyperparameter optimization.
- Implement face detection before classification.
- Develop an interactive application using Streamlit.
- Explore real-time facial expression classification.

## Conclusion

This project demonstrates an end-to-end deep learning approach to facial expression classification.

By comparing a custom CNN, a frozen MobileNetV2 architecture, and a fine-tuned MobileNetV2 model, the project explores the effectiveness of different computer vision techniques while addressing challenges such as class imbalance, limited image resolution, and model interpretability.

## Author

**Mukesh Regar**

Data Science and Machine Learning Enthusiast

- GitHub: https://github.com/MukeshRegar91

## Acknowledgements

This project was developed as an individual deep learning capstone project for academic and educational purposes.

## Evaluation notes
The notebook identifies duplicate images but does not remove them before the provided train/validation split, and selects the final model using test macro F1. Before reporting an independent final test estimate, deduplicate across splits, select models using validation metrics, and evaluate the locked model on a separate test set.
