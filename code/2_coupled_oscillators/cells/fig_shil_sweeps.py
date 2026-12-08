# fig_shil_sweeps_grid_size (cell 45 of the notebook) from the stored CSVs, with "Hebbian" called "linear".
SUM_COUPLINGS["hebbian"] = ("linear", BLUE, "o")
shil_sweeps_grid(data=size_sweep_data(), name="fig_shil_sweeps_grid_size",
                 title="SHIL: discretized codebook; softmax clean-up with the size of the inner product")
