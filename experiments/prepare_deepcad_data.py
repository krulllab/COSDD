import numpy as np
import tifffile as tif


def clip(path):
    image = tif.imread(path)
    mins = image.min(-1).min(-1)
    max_ = mins.max()
    # Check if image is already processed
    if np.all(mins == max_):
        return
    clipped_image = np.clip(image, max_, None)
    mins = clipped_image.min(-1).min(-1)
    tif.imwrite(path, clipped_image.astype(np.uint16))


clip("./data/soma/lowSNR/550Vx575H_FOV_30Hz_0.2power_00001_MC.tif")
clip("./data/dendrite/lowSNR/550Vx575H_FOV_30Hz_0.2power_00004_MC.tif")


def subsample(path):
    image = tif.imread(path)
    # Check if image is already processed
    if image.shape[-1] == 256 and image.shape[-2] == 256:
        return
    subsampled_image = image[:, ::2, ::2]
    tif.imwrite(path, subsampled_image)

subsample("./data/soma/highSNR/550Vx575H_FOV_30Hz_0.2power_00001_MC.tif")
subsample("./data/soma/lowSNR/550Vx575H_FOV_30Hz_0.2power_00001_MC.tif")
subsample("./data/dendrite/highSNR/550Vx575H_FOV_30Hz_0.2power_00004_MC.tif")
subsample("./data/dendrite/lowSNR/550Vx575H_FOV_30Hz_0.2power_00004_MC.tif")
