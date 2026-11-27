import csv

import numpy as np
from tensorflow.keras.applications.inception_v3 import (InceptionV3,
                                                        preprocess_input)
from tensorflow.keras.preprocessing import image


def _load_and_preprocess_image(img_path):
    """Resize to InceptionV3's native input size so images can be batched"""
    img = image.load_img(img_path, target_size=(299, 299))
    img_array = image.img_to_array(img)
    img_array = preprocess_input(img_array)
    return img_array


def get_image_embeddings(image_files, batch_size=64, save_to_csv=True):
    """
    Get embeddings for a list of image files using InceptionV3.
    Args:
        image_files (list): List of image file paths.
        batch_size (int): Number of images to process in a batch.
        save_to_csv (bool): Whether to save the image embeddings to a CSV file.
    Returns:
        paths (list): List of successfully processed image paths.
        embeddings (np.ndarray): Array of image embeddings.
    """

    # Load the InceptionV3 model without the top classification layer
    base_model = InceptionV3(include_top=False, weights="imagenet", pooling="avg")

    paths = []
    embeddings = []

    # Load and embed in chunks so all images don't have to sit in memory at once
    for start in range(0, len(image_files), batch_size):
        batch_paths = []
        batch = []
        for img_path in image_files[start : start + batch_size]:
            if "bad" in img_path:
                continue

            try:
                batch.append(_load_and_preprocess_image(img_path))
                batch_paths.append(img_path)
            except Exception as e:
                print(f"Error processing image {img_path}: \n{e}")

        if batch:
            embeddings.append(base_model.predict_on_batch(np.stack(batch)))
            paths.extend(batch_paths)
        print(f"Embedded {len(paths)}/{len(image_files)} images", end="\r")
    print("\nDone embedding images.")

    # Save embeddings to a CSV file
    if save_to_csv:
        with open(
            "artifacts/image_embeddings_iV3.csv", "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.writer(f)
            writer.writerow(["image_id", "embedding"])
            for img_path, embedding in zip(paths, np.concatenate(embeddings)):
                writer.writerow([img_path, embedding.tolist()])

    return paths, np.concatenate(embeddings)
