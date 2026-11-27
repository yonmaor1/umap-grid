# umap-grid
create a visually sorted image grid with UMAP dimension reduced image embeddings

![penny grid](./docs/example.png)

## quick start
Place all of your images in a directory, ie `./frames/`, then
```bash
# without installing anything:
uv tool run umap-grid -i ./frames/ 

# or if you have the repo cloned, you can
python umap_grid.py -i ./frames/ 
```

This will save the final grid in `./out.png`, and intermediary artifacts in `./artifacts/`

## slightly slower start
You can optionally specify the following arguments:
```
-o OUTPUT_IMAGE, --output-image OUTPUT_IMAGE
                    Name of the output stitched image. Default is ./out.png
-w IMAGE_WIDTH, --image-width IMAGE_WIDTH
                    Width of each input image. If not specified, will use width of first image in the input dir
-H IMAGE_HEIGHT, --image-height IMAGE_HEIGHT
                    Height of each input image. Default is image_width (or its default value)
-g GRID_SIZE, --grid-size GRID_SIZE
                    Size of the square output grid. Default is floor(sqrt(<n_images>))
-r GRID_ROWS, --grid-rows GRID_ROWS
                    Number of rows in the output grid. Default is GRID_SIZE, otherwise grid will be rectangular
```

The basic call generates artifacts in `./artifacts/`. You can specify:
```
-q, --no-artifacts    Don't save any artifacts (embeddings, pointcloud, grid) to disk
-e EMBEDDINGS, --embeddings EMBEDDINGS
                    Use existing embeddings from a CSV file instead of generating new ones
```