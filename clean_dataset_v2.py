"""
Cleans the PetImages dataset folder before training.
Uses TensorFlow's own image decoder (same one training uses) to test each file.
Deletes any file that fails to decode as a valid 3-channel image.
Run this ONCE before running Assignment-9.py.
"""

import os
import tensorflow as tf

DATA_DIR = r"C:\Users\Mohd Bashar\Downloads\archive\PetImages"  # update if your path differs

removed = 0
checked = 0

for class_name in os.listdir(DATA_DIR):
    class_path = os.path.join(DATA_DIR, class_name)
    if not os.path.isdir(class_path):
        continue

    for fname in list(os.listdir(class_path)):
        fpath = os.path.join(class_path, fname)
        checked += 1

        bad = False

        # Remove zero-byte files
        if os.path.getsize(fpath) == 0:
            bad = True
        else:
            try:
                raw = tf.io.read_file(fpath)
                img = tf.io.decode_image(raw, channels=3, expand_animations=False)
                # Force evaluation to catch decode errors
                _ = img.shape
            except Exception:
                bad = True

        if bad:
            try:
                os.remove(fpath)
                removed += 1
            except Exception as e:
                print(f"Could not remove {fpath}: {e}")

        if checked % 2000 == 0:
            print(f"Checked {checked} files so far, removed {removed}...")

print(f"\nDone. Checked {checked} files total. Removed {removed} bad files.")