# Atomic Structure Generation from STEM Images (`stem-atomgen-repo`)

Baseline pipeline and reproducible submission for **Microscopy Hackathon 3 — Challenge 2.8: Atomic structure from STEM images** (`AtomGen` benchmark on `jarvis-leaderboard`).

## Overview

This repository predicts 2D crystal structure descriptions (lattice lengths, angles, fractional atomic coordinates, atom species, and Miller index) from grayscale `256x256` STEM images in the `knc6/microscopygpt-c2db-stem` dataset.

* **Dataset:** [`knc6/microscopygpt-c2db-stem`](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem)
  * **Train split:** 3,155 samples (used exclusively for fitting and local validation)
  * **Test split:** 352 samples (strictly held out for final `csv.zip` prediction generation)
* **Columns:** `id`, `image` (PIL grayscale `256x256`, mode `L`), `question`, `answer`, `messages`
* **Target format:** ` // a b c // alpha beta gamma // Elem x y z ... . The miller index is (h k l).`
* **YouTube link:** [Video Recording](https://youtu.be/zJm9tsRPuL4)
## Repository Structure

```text
.
├── scripts/
│   ├── inspect_data.py     # Inspects splits, schema, image sizes, and sample captions
│   └── run_baseline.py     # Runs train-only baseline, logs metrics, and writes csv.zip
├── run.sh                  # End-to-end reproducible execution script
├── env.yml                 # Conda environment specification
├── requirements.txt        # Pip requirements
├── LICENSE                 # MIT License
└── .gitignore              # Excludes .venv/, data/, outputs/, checkpoints/, and .env
```

*Acknowledgments: Gemini was used for workflow guidance, documentation drafting, and troubleshooting during this submission.*
