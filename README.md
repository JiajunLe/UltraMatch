<h1 align="center">UltraMatch: Transport Path Routing for Ultra-Fast and Memory-Efficient Image Matching</h1>

<p align="center">
  <a href="https://scholar.google.com/citations?user=uWhzrG4AAAAJ&hl=zh-CN">Jiajun Le</a> &middot;
  <a href="https://scholar.google.com/citations?user=h-9Ub_cAAAAJ&amp;hl=zh-CN">Yifan Lu</a> &middot;
  <a href="https://scholar.google.com/citations?user=bxuEALEAAAAJ&amp;hl=zh-CN">Zizhuo Li</a> &middot;
  <a href="https://scholar.google.com/citations?user=LaT72N4AAAAJ&amp;hl=zh-CN&amp;oi=sra">Lei Cao</a> &middot;
  <a href="https://scholar.google.com/citations?user=WNH2_rgAAAAJ&amp;hl=zh-CN">Junjun Jiang</a> &middot;
  <a href="https://scholar.google.com/citations?user=73trMQkAAAAJ&amp;hl=zh-CN&amp;oi=sra">Jiayi Ma</a>
</p>

<p align="center">
  <a href="https://jiajunle.github.io/UltraMatch/"><img src="assets/project-page-badge.svg" alt="Project Page" height="20"></a>
  <a href="https://github.com/JiajunLe/UltraMatch"><img src="assets/code-badge.svg" alt="Code: UltraMatch" height="20"></a>
  <a href="https://arxiv.org/abs/2609.36980"><img src="assets/paper-badge.svg" alt="Paper: arXiv:2609.36980" height="20"></a>
  <a href="https://github.com/JiajunLe/UltraMatch/releases/tag/v1.0.0"><img src="assets/weights-badge.svg" alt="Weights: v1.0.0" height="20"></a>
  <a href="#citation"><img src="assets/citation-badge.svg" alt="Citation: BibTeX" height="20"></a>
</p>

<table width="100%" align="center">
  <tr>
    <td width="100%" align="left">
      <div>
        <img src="assets/video-icon.svg" alt="" width="16" height="16" align="absmiddle">&nbsp; UltraMatch video demo &middot; <a href="https://github.com/JiajunLe/UltraMatch/raw/refs/heads/main/assets/ultramatch-eloftr-demo.mp4">Download video (MP4)</a><br>
        <img src="assets/demo-divider.svg" alt="" width="1200" height="1">
      </div>
      <img src="assets/ultramatch-eloftr-demo.webp" alt="Continuous image matching comparison between UltraMatch and ELoFTR." width="100%">
    </td>
  </tr>
</table>

## News
**[2026-12-18]** The UltraMatch paper has been accepted to ICLR 2027!

**[2026-11-24]** The UltraMatch code and [pretrained weights](https://github.com/JiajunLe/UltraMatch/releases/tag/v1.0.0) are now publicly available.

**[2026-09-29]** The UltraMatch paper has been submitted to arXiv.

<a id="overview"></a>

-----

<p align="center">
  <img src="assets/intro.jpg" alt="Resolution scalability of UltraMatch." width="49%">
  <img src="assets/efficiency.png" alt="Latency versus peak GPU memory on MegaDepth-1500; bubble size indicates relative pose AUC at 5 degrees." width="46%">
</p>

<p align="center">
  <em>UltraMatch is an efficient, scalable semi-dense image matcher that routes computation to a small set of promising matching paths. Instead of constructing a full token-to-token matching matrix, a lightweight Transport Path Router ranks candidate target blocks for each source block and retains only a small subset. Matching then runs over the selected paths. The routing strategy can be readily integrated into other semi-dense matchers.</em>
</p>

<details>
<summary><strong>Model architecture</strong></summary>

<p align="center">
  <img src="assets/overview.jpg" alt="UltraMatch architecture: reparameterized feature extraction, feature interaction, Transport Path Routing, sparse global Dual-Softmax, and a tiny fine matching head." width="100%">
</p>

</details>

## Installation

Run these commands from the repository root on Linux with a CUDA-capable GPU. The evaluation scripts use PyTorch 2.0.0 with CUDA 11.8.

```bash
conda env create -f environment.yaml
conda activate ultramatch
python -m pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

## Single-pair demo

Download [outdoor.ckpt](https://github.com/JiajunLe/UltraMatch/releases/download/v1.0.0/outdoor.ckpt) to `weights/outdoor.ckpt`. Run the [demo notebook](demo_single_pair.ipynb) to visualize matches on the ScanNet and PhotoTourism examples.

## Data preparation

- **Evaluation.** Download the [MegaDepth-1500 and ScanNet-1500 test sets](https://drive.google.com/drive/folders/1DOcOPZb3-5cWxLqn256AhwUVjBPifhuf). Place or symlink `Undistorted_SfM/` under `data/megadepth/test/` and the ScanNet `scene*` folders under `data/scannet/test/`.
- **Training.** Follow the [LoFTR data guide](https://github.com/zju3dv/LoFTR/blob/master/docs/TRAINING.md#dataset-setup). Link the full MegaDepth images (`Undistorted_SfM/`) and depth maps (`phoenix/`) under both `data/megadepth/train/` and `data/megadepth/test/` for training and validation. Place the extracted scene indices in `data/megadepth/index/`.

## Evaluation

Run the following scripts to evaluate UltraMatch on MegaDepth-1500 (outdoor) and ScanNet-1500 (indoor) with the default settings.

```bash
bash scripts/reproduce_test/outdoor.sh   # MegaDepth-1500, 1152 × 1152
bash scripts/reproduce_test/indoor.sh    # ScanNet-1500, 640 × 480
```

The scripts use the settings in the model and data configuration files. To override a setting for one run, pass it to the script. For example, to keep four target blocks per source block on MegaDepth-1500, run:

```bash
bash scripts/reproduce_test/outdoor.sh --route_topk 4
```

## Training
Train UltraMatch on MegaDepth.

```bash
bash scripts/reproduce_train/outdoor.sh
```

## Benchmarks and Transferability

### High-resolution scalability

<p align="center">
  <img src="assets/inference-runtime.png" alt="Inference runtime as input resolution increases on ETH3D." width="32%">
  <img src="assets/inference-memory.png" alt="Peak inference GPU memory as input resolution increases on ETH3D." width="32%">
  <img src="assets/training-memory.png" alt="Peak training GPU memory as input resolution increases." width="32%">
</p>
<p align="center">
  <img src="assets/pose-auc5.png" alt="Relative pose AUC at 5 degrees as input resolution increases." width="32%">
  <img src="assets/gt-route-coverage.png" alt="Ground-truth route coverage as input resolution increases." width="32%">
  <img src="assets/router-score-time-share.png" alt="Routing time as a proportion of total inference time across input resolutions." width="32%">
</p>

<p align="center">
  <em>UltraMatch runs substantially faster and uses less GPU memory than the other matchers at comparable resolutions. It reaches 6K inference on a single RTX 3090 with 7.82 GiB of peak memory. With halo expansion, the router covers 80% of ground-truth routes at 2K and 53% at 6K.</em>
</p>

### Transferability of Transport Path Routing

AUC, runtime, and memory are shown as **Original / Routing**.

<table align="center">
  <thead>
    <tr>
      <th align="left">Method</th>
      <th align="center">AUC@10° ↑</th>
      <th align="center">End-to-end (ms) ↓</th>
      <th align="center">Coarse matching (ms) ↓</th>
      <th align="center">Memory (GiB) ↓</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">ELoFTR</td>
      <td align="center">71.2 / <strong>71.9</strong></td>
      <td align="center">141.61 / 76.41 (<strong>1.85×</strong>)</td>
      <td align="center">77.88 / 7.46 (<strong>10.44×</strong>)</td>
      <td align="center">8.64 / 2.02 (<strong>−76.6%</strong>)</td>
    </tr>
    <tr>
      <td align="left">JamMa</td>
      <td align="center">70.6 / <strong>71.3</strong></td>
      <td align="center">362.64 / 187.05 (<strong>1.94×</strong>)</td>
      <td align="center">204.54 / 7.05 (<strong>29.02×</strong>)</td>
      <td align="center">5.49 / 1.43 (<strong>−74.0%</strong>)</td>
    </tr>
    <tr>
      <td align="left">SLiM</td>
      <td align="center"><strong>69.2</strong> / 68.5</td>
      <td align="center">193.30 / 147.30 (<strong>1.31×</strong>)</td>
      <td align="center">59.72 / 14.22 (<strong>4.20×</strong>)</td>
      <td align="center">5.14 / 4.06 (<strong>−21.0%</strong>)</td>
    </tr>
    <tr>
      <td align="left">EDM</td>
      <td align="center">71.2 / <strong>72.1</strong></td>
      <td align="center">83.58 / 41.56 (<strong>2.01×</strong>)</td>
      <td align="center">47.74 / 4.73 (<strong>10.09×</strong>)</td>
      <td align="center">8.24 / 0.60 (<strong>−92.7%</strong>)</td>
    </tr>
  </tbody>
</table>

<p align="center">
  <em>We recommend adding <strong>Transport Path Routing</strong> to your matcher for more efficient training and inference.</em>
</p>


## Acknowledgements

UltraMatch is based on [EDM](https://github.com/chicleee/EDM) and [EfficientLoFTR](https://github.com/zju3dv/EfficientLoFTR). We thank the authors of both projects for their excellent work.

## Citation

If you find UltraMatch useful in your research, please cite our work. 

```bibtex
@article{le2026ultramatch,
  title={UltraMatch: Transport Path Routing for Ultra-Fast and Memory-Efficient Image Matching},
  author={Le, Jiajun and Lu, Yifan and Li, Zizhuo and Cao, Lei and Jiang, Junjun and Ma, Jiayi},
  journal={arXiv preprint arXiv:2609.36980},
  year={2026}
}
```
