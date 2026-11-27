import glob
import os
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
import umap.umap_ as umap
import rasterfairy
from PIL import Image
import argparse

# rasterfairy still uses np.float, which was removed in NumPy 1.24
np.float = float

parser = argparse.ArgumentParser(
    description="create an image grid sorted via umap dimention reduction."
)
parser.add_argument(
    "-i", "--input-dir", type=str, required=True, help="Directory of input images"
)
parser.add_argument(
    "-o",
    "--output-image",
    type=str,
    default="out.png",
    help="Name of the output stitched image. Default is ./out.png",
)
parser.add_argument(
    "-w", "--image-width", type=int, required=True, help="Width of each input image"
)
parser.add_argument(
    "-H",
    "--image-height",
    type=int,
    default=-1,
    help="Height of each input image. Default is image_width",
)
parser.add_argument(
    "-g",
    "--grid-size",
    type=int,
    required=True,
    help="Size of the square output grid. If -r is provided, this only specifies the number of columns and the grid will be rectangular",
)
parser.add_argument(
    "-r", "--grid-rows", type=int, default=-1, help="Number of rows in the output grid"
)

args = parser.parse_args()

# GET IMAGE EMBEDDINGS

def load_and_preprocess_image(img_path):
    # Resize to InceptionV3's native input size so images can be batched
    img = image.load_img(img_path, target_size=(299, 299))
    img_array = image.img_to_array(img)
    img_array = preprocess_input(img_array)
    return img_array


def get_image_embeddings(image_files, batch_size=64):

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
                batch.append(load_and_preprocess_image(img_path))
                batch_paths.append(img_path)
            except Exception as e:
                print(f"Error processing image {img_path}: \n{e}")

        if batch:
            embeddings.append(base_model.predict_on_batch(np.stack(batch)))
            paths.extend(batch_paths)
        print(f"Embedded {len(paths)}/{len(image_files)} images", end="\r")
    print("\nDone embedding images.")

    # # Save embeddings to a CSV file
    # with open('image_embeddings_iV3_blackbg.csv', 'w', newline='') as f:
    #     writer = csv.writer(f)
    #     writer.writerow(['image_id', 'embedding'])
    #     for img_id, embedding in embeddings_dict.items():
    #         writer.writerow([img_id, embedding.tolist()])

    return paths, np.concatenate(embeddings)


# GET UMAP DIMENTION REDUCTION


def umap_dimention_reduction(feature_data):

    reducer = umap.UMAP(compatibility_layout=True)
    # feature_data = pd.read_csv('image_embeddings_iV3_blackbg.csv')

    embedding = reducer.fit_transform(feature_data)
    # print(embedding.shape)
    return embedding

    # Save the UMAP embeddings to a CSV file
    # with open('image_embeddings_iV3_umap_blackbg.csv', 'w', newline='') as f:
    #     writer = csv.writer(f)
    #     writer.writerow(['image_id', 'embedding'])
    #     for i, e in enumerate(embedding):
    #         writer.writerow([i, e.tolist()])

    # plt.scatter(embedding[:, 0], embedding[:, 1])
    # plt.show()


# RECTANGLE GRID


def map(val, ilo, ihi, olo, ohi):
    return olo + (ohi - olo) * ((val - ilo) / (ihi - ilo))


def relp(pointcloud):

    # TODO: don't repeat this code
    grid_width = args.grid_size
    grid_height = args.grid_rows if args.grid_rows > 0 else args.grid_size
    n_points = grid_width * grid_height
    pointcloud = pointcloud[:n_points]

    grid = rasterfairy.transformPointCloud2D(
        pointcloud, target=(grid_width, grid_height)
    )

    grid = np.array(grid[0])

    return grid


def stitch_image(paths, grid):

    # TODO: don't repeat this code
    grid_width = args.grid_size
    grid_height = args.grid_rows if args.grid_rows > 0 else args.grid_size
    n_points = grid_width * grid_height
    image_width = args.image_width
    image_height = args.image_height if args.image_height > 0 else args.image_width

    canvas_width = image_width * grid_width
    canvas_height = image_height * grid_height
    canvas = Image.new("RGB", (canvas_width, canvas_height))

    for i, (image_path, (x, y)) in enumerate(zip(paths, grid)):
        x = int(x)
        y = int(y)

        print(f"{round(100*(i / n_points), 1)}% : {image_path}", end="\r")
        img = Image.open(image_path).resize((image_width, image_height))

        canvas.paste(img, (x * image_width, y * image_height))

    print("\nSaving the final image...")
    canvas.show()

    output_path = args.output_image
    canvas.save(output_path)
    print(f"Stitched image saved as {output_path}")


def main():
    image_files = sorted(glob.glob(os.path.join(args.input_dir, "*.png")))
    paths, embeddings = get_image_embeddings(image_files)
    pointcloud = umap_dimention_reduction(embeddings)
    grid = relp(pointcloud)
    stitch_image(paths, grid)

