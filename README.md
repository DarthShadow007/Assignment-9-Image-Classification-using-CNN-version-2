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
| Test Accuracy | `_____` |
| Precision | `_____` |
| Recall | `_____` |
| F1-Score | `_____` |

- Confusion Matrix: see `Assignment-9.ipynb` output
- Accuracy vs Epoch graph: see `Assignment-9.ipynb` output
- Loss vs Epoch graph: see `Assignment-9.ipynb` output

**Observations:**
1. *TODO*
2. *TODO*
3. *TODO*
4. *TODO*

## Conclusion
*(Insert your 100–150 word conclusion from the notebook here — cover key findings, the importance of convolution and pooling layers, one advantage of CNN over ANN for image classification, and one limitation of CNN.)*
