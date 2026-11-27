import numpy as np
import rasterfairy


def map(val, ilo, ihi, olo, ohi):
    return olo + (ohi - olo) * ((val - ilo) / (ihi - ilo))


def do_relp(pointcloud, grid_size, grid_rows):
    """Rectangular interpolation of a point cloud to a grid using rasterfairy."""
    # TODO: don't repeat this code
    grid_width = grid_size
    grid_height = grid_rows if grid_rows > 0 else grid_size
    n_points = grid_width * grid_height
    pointcloud = pointcloud[:n_points]

    grid = rasterfairy.transformPointCloud2D(
        pointcloud, target=(grid_width, grid_height)
    )

    grid = np.array(grid[0])

    return grid
