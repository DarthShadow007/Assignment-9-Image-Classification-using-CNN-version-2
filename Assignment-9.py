# # Assignment 9 — Image Classification using CNN (Cats vs Dogs)
# 
# **Dataset:** [Cats vs Dogs — Kaggle](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset)
# 
# Run this notebook in **Google Colab** (Runtime → Change runtime type → GPU) or **Kaggle Notebooks** for fastest training.
# 
# ### Setup (Kaggle dataset download)
# If running in Colab, upload your `kaggle.json` API token first, then run the cell below.
# If running directly on Kaggle Notebooks, skip the download cell — just add the dataset via "Add Data" and update `DATA_DIR` accordingly.

# Install/import core libraries
import os, shutil, random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import (confusion_matrix, precision_score,
                              recall_score, f1_score, accuracy_score,
                              classification_report)
import seaborn as sns

print("TensorFlow version:", tf.__version__)
print("GPU available:", tf.config.list_physical_devices('GPU'))

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# --- OPTIONAL: Download dataset directly from Kaggle (Colab) ---
# 1. Get your kaggle.json from https://www.kaggle.com/settings -> Create New API Token
# 2. Upload it when prompted below (Colab only)

# from google.colab import files
# files.upload()  # upload kaggle.json
# !mkdir -p ~/.kaggle
# !cp kaggle.json ~/.kaggle/
# !chmod 600 ~/.kaggle/kaggle.json
# !kaggle datasets download -d bhavikjikadara/dog-and-cat-classification-dataset -p data --unzip

DATA_DIR = r"C:\Users\Mohd Bashar\Downloads\archive\PetImages" # update this path to wherever the dataset ends up after extraction


# ## Task 1: Data Understanding (2 Marks)

# 1 & 2. Load dataset and display folder structure
def show_folder_structure(root, max_depth=2):
    for dirpath, dirnames, filenames in os.walk(root):
        depth = dirpath.replace(root, '').count(os.sep)
        if depth > max_depth:
            continue
        indent = '  ' * depth
        print(f"{indent}{os.path.basename(dirpath)}/  ({len(filenames)} files)")

show_folder_structure(DATA_DIR)


# Identify class subfolders (adjust names to match actual extracted folder structure)
classes = [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
print("Classes found:", classes)
print("Number of classes:", len(classes))

total_images = 0
for c in classes:
    class_path = os.path.join(DATA_DIR, c)
    n = len([f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    print(f"  {c}: {n} images")
    total_images += n
print("Total number of images:", total_images)


# 3. Display five sample images with class labels
from PIL import Image

sample_files = []
for c in classes:
    class_path = os.path.join(DATA_DIR, c)
    imgs = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    for f in imgs[:3]:
        sample_files.append((os.path.join(class_path, f), c))

sample_files = sample_files[:5]

plt.figure(figsize=(15, 3))
for i, (path, label) in enumerate(sample_files):
    img = Image.open(path)
    plt.subplot(1, 5, i + 1)
    plt.imshow(img)
    plt.title(label)
    plt.axis('off')
plt.tight_layout()
plt.show()


# 4. Image dimensions (sample check across a few images)
dims = []
for path, label in sample_files:
    with Image.open(path) as im:
        dims.append(im.size)
print("Sample image dimensions (width, height):", dims)


# ## Task 2: Data Preprocessing (2 Marks)

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=VALIDATION_SPLIT,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=VALIDATION_SPLIT,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

class_names = train_ds.class_names
print("Class names:", class_names)


# Normalize pixel values to [0, 1]
normalization_layer = layers.Rescaling(1./255)

train_ds_norm = train_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds_norm = test_ds.map(lambda x, y: (normalization_layer(x), y))

# Performance: cache + prefetch
AUTOTUNE = tf.data.AUTOTUNE
train_ds_norm = train_ds_norm.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
test_ds_norm = test_ds_norm.cache().prefetch(buffer_size=AUTOTUNE)


# ## Task 3: Model Development (3 Marks)

model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()


EPOCHS = 10

history = model.fit(
    train_ds_norm,
    validation_data=test_ds_norm,
    epochs=EPOCHS
)


# ## Task 4: Model Evaluation (2 Marks)

# Test accuracy
test_loss, test_accuracy = model.evaluate(test_ds_norm)
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Loss: {test_loss:.4f}")


# Predictions for precision, recall, F1, confusion matrix
y_true = []
y_pred = []

for images, labels in test_ds_norm:
    preds = model.predict(images, verbose=0)
    preds = (preds > 0.5).astype(int).flatten()
    y_pred.extend(preds)
    y_true.extend(labels.numpy().astype(int).flatten())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
print("\nClassification Report:\n", classification_report(y_true, y_pred, target_names=class_names))


# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


# Accuracy vs Epoch
plt.figure(figsize=(6, 4))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy vs Epoch')
plt.legend()
plt.show()

# Loss vs Epoch
plt.figure(figsize=(6, 4))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss vs Epoch')
plt.legend()
plt.show()


# ### Observations (fill in with your actual results after running)
# 
# 1. *e.g. Training accuracy increased steadily across epochs while validation accuracy plateaued around epoch X, suggesting mild overfitting.*
# 2. *e.g. Precision and recall were close in value, indicating the model does not strongly favor one class over the other.*
# 3. *e.g. Most misclassifications in the confusion matrix occurred between visually similar poses/breeds.*
# 4. *e.g. Loss curves show the model converged within N epochs without major divergence between train and validation loss.*

# ## Task 5: Conclusion (1 Mark)
# 
# *(Write your 100–150 word conclusion here after reviewing your actual results. Cover: key findings, importance of convolution and pooling layers, one advantage of CNN over ANN for image classification, and one limitation of CNN.)*
# 
# **Draft to adapt:**
# 
# This CNN model classified cat and dog images with an accuracy of **[insert accuracy]%** after 10 epochs. Convolutional layers were essential for automatically learning spatial features — edges, textures, and shapes — directly from raw pixels, removing the need for manual feature engineering. Pooling layers reduced the spatial dimensions of feature maps, which lowered computational cost and made the model more robust to small translations and distortions in the images. Compared to a standard ANN, this CNN's key advantage is that it preserves spatial relationships between pixels, since a plain ANN would flatten the image and lose that structure entirely, making it far less effective for image tasks. One limitation of this CNN is that it requires a large, labeled dataset and considerable compute (especially GPU) to train effectively, and it can still struggle with images that differ significantly from the training distribution (e.g. unusual poses, occlusion, or lighting).