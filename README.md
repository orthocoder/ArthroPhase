# ArthroPhase

Code for *ArthroPhase: a novel dataset and method for phase recognition in arthroscopic video*
(Computer Assisted Surgery, 2025).

- Paper: https://doi.org/10.1080/24699322.2025.2508144
- ACL27 dataset: https://doi.org/10.5281/zenodo.14288900

## Run

Requirements: Python 3.11, PyTorch with CUDA (`pip install -r requirements.txt`), FFmpeg.

Put `video1.mp4 ... video27.mp4` and `video01-phase.txt ... video27-phase.txt` into one folder, then:

```bash
python preprocess/extract_frames.py --videos /path/to/ACL27
python preprocess/build_lists.py --labels /path/to/ACL27
python preprocess/mean_std.py

python train_stage1.py
python train_stage2.py
```
