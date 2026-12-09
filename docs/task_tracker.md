# Task tracker: Team 12

The work is split into five workstreams, one owner each. Status meanings: **Verified** = executed and checked with evidence; **Pending** = still to be done.

| # | Task | Owner | Priority | Depends on | Status | Evidence |
|---|---|---|---|---|---|---|
| 1 | Dataset (IXI T2 subset), slice extraction, uint8 conversion | Ahmed Hashem Ahmed Saleh | High | – | Verified | `data/samples/*.png/json`, `src/mri_enhance/data.py` |
| 2 | Sequential CPU reference (histogram, HE, Gaussian, Sobel, pipeline) | Ahmed Hashem Ahmed Saleh | High | 1 | Verified | `tests/test_cpu_reference.py` (vs NumPy/SciPy) |
| 3 | Histogram + equalization kernels (atomics, privatisation, scan, LUT) | Ahmed Salah Gioshi Elshenawy | High | 2 | Verified | `kernels/histogram.cu`, `kernels/equalization.cu`, exact tests |
| 4 | Gaussian kernels (global, shared tile, separable) | Ahmed Wael Shenif Mahmoud | High | 2 | Verified | `kernels/gaussian.cu`, exact tests for all block sizes |
| 5 | Sobel kernels (stencil, warp-shuffle max, normalise) | Ahmed Wael Shenif Mahmoud | High | 2 | Verified | `kernels/sobel.cu`, exact tests |
| 6 | Host backends (PyCUDA, CuPy) and device-resident pipeline | Ahmed Salah Gioshi Elshenawy | High | 3–5 | Verified with CuPy; PyCUDA pending Colab | `gpu_backend.py`, `cuda_pipeline.py` |
| 7 | Test suite and validation | Mohamed El Sayed Abdelaziz El Sayed | High | 2–6 | Verified | 433 passed (`pytest tests`) |
| 8 | Benchmarks: timing, block sweep, contention, transfers | Mohamed El Sayed Abdelaziz El Sayed | High | 6 | Verified | `benchmarks/results/rtx4060_local/*.csv` |
| 9 | Figures and generated analysis | Mohamed El Sayed Abdelaziz El Sayed | Medium | 8 | Verified | `figures/*.png`, `SUMMARY.md` |
| 10 | Colab notebook (generated from src) | Abdullah Mohamed Khalifa Mansour | High | 2–9 | Verified locally; Colab run pending | `notebooks/executed/…_RTX4060.ipynb` (0 errors) |
| 11 | Presentation + speaker notes + Q&A preparation | Abdullah Mohamed Khalifa Mansour | High | 8–9 | Verified (validated deck, ~8.7 min of notes) | `presentation/`, `docs/qa_preparation.md` |
| 12 | Documentation (README, docs/) | All | Medium | all | Verified | `README.md`, `docs/` |
| 13 | Run the notebook on Colab GPU, download results, optionally rebuild deck | All | High | 10 | **Pending** | see `FINAL_PROJECT_STATUS.md` |
| 14 | Rehearse the 10-minute talk | All | High | 11 | **Pending** | – |

The owner assignment matches the role table in the notebook. Change it there and here together if the team divides the work differently.
