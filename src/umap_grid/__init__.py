import argparse
import glob
import os
import csv
import json

import numpy as np
from PIL import Image

from .dimension_reduction import umap_dimention_reduction
from .embeddings import get_image_embeddings
from .relp import do_relp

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
    "-w", "--image-width", type=int, default=-1, help="Width of each input image"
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
    default=-1,
    help="Size of the square output grid. If -r is provided, this only specifies the number of columns and the grid will be rectangular",
)
parser.add_argument(
    "-r", "--grid-rows", type=int, default=-1, help="Number of rows in the output grid"
)

## options
parser.add_argument(
    "-q",
    "--no-artifacts",
    action="store_true",
    help="Don't save any artifacts (embeddings, pointcloud, grid) to disk",
)

parser.add_argument(
    "-e",
    "--embeddings",
    type=str,
    help="Use existing embeddings from a CSV file instead of generating new ones",
)

args = parser.parse_args()
artifacts = not args.no_artifacts


def stitch_image(paths, grid):
    """Stitch images together based on their grid positions and save the final image."""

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
    """Do the thing"""
    if artifacts:
        os.makedirs("artifacts", exist_ok=True)
    image_files = sorted(
        path
        for extension in ("png", "jpg", "jpeg", "webp")
        for path in glob.glob(os.path.join(args.input_dir, f"*.{extension}"))
    )
    print(f"Found {len(image_files)} images")
    # Generate grid values
    if args.image_width <= 0:
        with Image.open(image_files[0]) as first_image:
            args.image_width = first_image.width

    if args.grid_size <= 0:
        args.grid_size = int(np.floor(np.sqrt(len(image_files))))

    if args.grid_rows <= 0:
        args.grid_rows = args.grid_size

    print(
        f"Creating {args.grid_size}x{args.grid_rows} grid of {args.image_width}px-wide images"
    )

    if args.embeddings:
        # Load embeddings from the provided CSV file. csv.reader handles quoted
        # paths that contain commas.
        print(f"Loading embeddings from {args.embeddings}...")
        with open(args.embeddings, newline="") as embeddings_file:
            reader = csv.reader(embeddings_file)
            next(reader, None)  # header
            rows = list(reader)

        paths = [row[0] for row in rows]
        embeddings = np.asarray([json.loads(row[1]) for row in rows])
    else:
        paths, embeddings = get_image_embeddings(
            image_files, save_to_csv=artifacts, n_images=args.grid_size * args.grid_rows
        )
    pointcloud = umap_dimention_reduction(embeddings, save_to_csv=artifacts)
    grid = do_relp(pointcloud, args.grid_size, args.grid_rows)
    stitch_image(paths, grid)
