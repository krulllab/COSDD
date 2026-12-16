import numpy as np
import tifffile as tif
import os


low_snr = tif.imread("./data/mouse_nuclei/example2_digital_offset300.tif")

quantisation_factors = [1, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000]

for factor in quantisation_factors:
    quantised_low_snr = np.round(low_snr / factor).astype(np.uint16)
    directory = f"./data/mouse_nuclei/quantised_images/f{factor}/"
    os.makedirs(directory)
    tif.imwrite(f"{directory}example2_digital_offset300.tif", quantised_low_snr)
    ground_truth = quantised_low_snr.mean(0, keepdims=True).repeat(quantised_low_snr.shape[0], 0)
    high_snr_directory = f"{directory}high_snr/"
    os.mkdir(high_snr_directory)
    tif.imwrite(f"{high_snr_directory}example2_digital_offset300.tif", ground_truth)
