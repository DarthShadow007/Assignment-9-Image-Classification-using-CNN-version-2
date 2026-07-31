# Assignment 9 — Image Classification using CNN (Cats vs Dogs)

## Objective
Develop a Convolutional Neural Network (CNN) to automate the classification of pet images into **Cats** and **Dogs**, to support an animal welfare organization's image-sorting workflow.

## Dataset Link
[Cats vs Dogs — Kaggle (bhavikjikadara/dog-and-cat-classification-dataset)](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset)

> Dataset is **not included** in this repository — download it directly from the Kaggle link above.

## Libraries Used
- TensorFlow / Keras
- NumPy
- Matplotlib
- Seaborn
- scikit-learn (metrics: precision, recall, F1-score, confusion matrix)
- Pillow (PIL)

## Methodology
1. **Data Understanding** — Explored folder structure, class distribution, sample images, and image dimensions.
2. **Data Preprocessing** — Resized all images to 128×128, normalized pixel values to [0, 1], split into 80% training / 20% testing, and built TensorFlow `image_dataset_from_directory` data pipelines.
3. **Model Development** — Built and trained a CNN (architecture below) for 10 epochs using Adam optimizer and binary crossentropy loss.
4. **Model Evaluation** — Evaluated using test accuracy, precision, recall, F1-score, confusion matrix, and accuracy/loss curves.

## CNN Architecture
| Layer | Details |
|---|---|
| Conv2D | 32 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Conv2D | 64 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Conv2D | 128 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Flatten | — |
| Dense | 128 neurons, ReLU |
| Output | 1 neuron, Sigmoid |

**Compile settings:** Optimizer = Adam, Loss = Binary Crossentropy, Metric = Accuracy
**Training:** 10 epochs

## Results
*(Fill in after running the notebook)*

| Metric | Value |
|---|---|
| Test Accuracy | `0.8311` |
| Precision | `0.8491` |
| Recall | ` 0.8117` |
| F1-Score | `0.8300` |

- Confusion Matrix: see `Figure_1` output
- Accuracy vs Epoch graph: see `Figure_2` output
- Loss vs Epoch graph: see `Figure_3` output

Classification Report:
               precision    recall  f1-score   support

         Cat       0.81      0.85      0.83      2460
         Dog       0.85      0.81      0.83      2538

    accuracy                           0.83      4998
   macro avg       0.83      0.83      0.83      4998
weighted avg       0.83      0.83      0.83      4998

## Conclusion
*The CNN model achieved a test accuracy of 83.11%, with precision of 0.8491, recall of 0.8117, and F1-score of 0.8300, demonstrating reliable performance in distinguishing cats from dogs. The accuracy vs epoch and loss vs epoch graphs show the training accuracy climbing to nearly 99% while validation accuracy plateaued around 83%, and validation loss began rising after epoch 4, indicating the model started overfitting to the training data in later epochs. Convolutional layers were essential for automatically learning spatial features like edges, textures, and shapes directly from pixel data, while pooling layers reduced spatial dimensions, lowering computation and helping the model generalize better. A key advantage of CNNs over traditional ANNs is their ability to preserve spatial relationships between pixels through local receptive fields, rather than flattening images into unstructured vectors. However, a notable limitation is CNNs' tendency to overfit on smaller datasets without adequate regularization or data augmentation, as reflected in the diverging train/validation loss curves observed here.*
