# Small Networks and Large Vision Language Models for Reading Analog Clocks

Submission for reading the time on real clock photos from the TickTockVQA benchmark: a COCO detector crops the clock, and a small convolutional network reads the hour and the minute.

## Code

| file | what it does |
|---|---|
| `src/data.py` | downloads TickTockVQA and the released 2022 model weights, checks the data, makes the validation split |
| `src/detect.py` | runs the COCO pretrained Faster R-CNN from torchvision on every photo to find the clocks (not retrained) |
| `src/rulecheck.py` | picks which box to use when a photo has several, on validation photos |
| `src/views.py` | makes the 224 x 224 inputs: whole photos and clock crops |
| `src/models.py` | the readers: ResNet, ConvNeXt, MobileNet, small CNN and the 2022 clock reader |
| `src/train.py` | trains and evaluates one reader |
| `src/synclock.py`, `synth.py` | synthetic clock generator of the 2022 paper |
| `src/vlm.py` | runs Qwen2-VL-2B on the same photos |
| `src/metrics.py`, `evaluate.py` | metrics and result tables |
| `src/figures.py` | figures |
| `scripts/run_experiments.sh` | the exact command for every training run |
| `scripts/run_all.sh` | the whole study from scratch |

`results/` has the result tables and one summary per run (`runs/`), and `figures/` has the figures.

## Run

Python 3.12 and PyTorch with CUDA (one RTX 4070 SUPER, 12 GB, was used).

```
pip install -r requirements.txt
bash scripts/run_all.sh
```

## Data and licenses

TickTockVQA (Choi et al., CVPR 2026 Findings) is downloaded from the Hugging Face Hub at a fixed revision. The photos shown in figures are listed in `figures/photo_credits.csv`. The 2022 model (Yang, Xie, Zisserman, CVPR 2022) and its synthetic clock generator are MIT licensed (`third_party/itsabouttime/LICENSE`).
