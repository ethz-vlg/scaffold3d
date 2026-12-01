<div align="center" style="line-height:1.2; margin:0; padding:0;">
<h1 style="margin-bottom:0em;">Scaffold3D: SfM-Conditioned Pointmap<br>Prediction for Multi-View 3D Reconstruction</h1>

<a href="https://ethz-vlg.github.io/scaffold3d/paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF-0072b2?logo=adobeacrobatreader&logoColor=white" alt="Paper"></a>
<a href="https://ethz-vlg.github.io/scaffold3d/"><img src="https://img.shields.io/badge/Project%20Page-009e73?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxjaXJjbGUgY3g9IjEyIiBjeT0iMTIiIHI9IjEwIi8%2BPHBhdGggZD0iTTEyIDJhMTQuNSAxNC41IDAgMCAwIDAgMjAgMTQuNSAxNC41IDAgMCAwIDAtMjAiLz48cGF0aCBkPSJNMiAxMmgyMCIvPjwvc3ZnPg%3D%3D" alt="Project Page"></a>
<a href="https://youtu.be/2Dl5fvxB7-s"><img src="https://img.shields.io/badge/Video-ff0000?logo=youtube&logoColor=white" alt="Video"></a>
<a href="https://ethz-vlg.github.io/scaffold3d/#qualitative"><img src="https://img.shields.io/badge/Interactive%203D%20Results-cc79a7?logo=threedotjs&logoColor=white" alt="Interactive 3D Results"></a>
<a href="https://huggingface.co/ethz-vlg/scaffold3d"><img src="https://img.shields.io/badge/Weights-e69f00?logo=huggingface&logoColor=white" alt="Weights"></a>
<br>
[**Frano Rajič**](https://m43.github.io/)<sup>1</sup> · 
[**Yutong Chen**](https://chenyutongthu.github.io)<sup>1</sup> · 
[**Haofei Xu**](https://haofeixu.github.io/)<sup>1</sup> · 
[**Zador Pataki**](https://github.com/Zador-Pataki)<sup>1</sup> · 
[**Marc Pollefeys**](https://people.inf.ethz.ch/marc.pollefeys/)<sup>1,2</sup> · 
[**Siyu Tang**](https://vlg.inf.ethz.ch/team/Prof-Dr-Siyu-Tang.html)<sup>1</sup>
<br>
<sup>1</sup>[ETH Zürich](https://vlg.inf.ethz.ch/) &emsp;
<sup>2</sup>[Microsoft](https://www.microsoft.com/)
<br>
**NeurIPS 2026**
</div>

<p align="center">
  <img alt="On an ETH3D scene, the feed-forward VGGT reconstruction has large 3D errors, the SfM scaffold is accurate but incomplete, and Scaffold3D conditioned on the scaffold is dense and accurate" src="assets/teaser.gif" width="100%">
</p>

Scaffold3D turns overlapping photos of a static scene into a dense 3D point cloud. It builds an accurate but incomplete 3D scaffold from matches across photos, then uses it to guide and align dense predictions from pairs of views.

## Reconstruct your own photos

[Install Scaffold3D](INSTALL.md) on a Linux machine with an NVIDIA GPU, then run these commands from the repository root, replacing the filenames with your own photos in capture order:

```sh
hf download ethz-vlg/scaffold3d scaffold3d.safetensors --local-dir weights

python scripts/reconstruct_scaffold3d.py --checkpoint weights/scaffold3d.safetensors \
  --output results/my-scene view1.jpg view2.jpg view3.jpg view4.jpg
```

Open **`results/my-scene/scene.ply`** in a point-cloud viewer to see the reconstruction. Start with at least two overlapping photos from the same camera; you don't need depth maps or camera poses.

<details>
<summary>Image size, view pairing, and NumPy output</summary>

Photos are resized and center-cropped to 512 × 384, the resolution used in the paper. The default configuration shares camera intrinsics across views. For up to 16 photos, prediction and alignment use every pair; for larger sets, they use neighboring views and connect the first and middle views to all others. Scaffold construction still uses every pair.

`reconstruction.npz` contains the cropped photos, dense and scaffold points with their validity masks, camera intrinsics, and world-to-camera extrinsics, all in input order. The reconstruction has arbitrary scale, not meters. Use a new output directory for each run.

</details>

## Evaluation and training

- [Evaluation](BENCHMARK.md): run the ETH3D benchmark or download the per-scene scores behind the paper tables.
- [Training](TRAINING.md): prepare the training data and fine-tune the released checkpoint.

## Acknowledgements and licenses

Our predictor builds on [MASt3R](https://github.com/naver/mast3r) and [DUSt3R](https://github.com/naver/dust3r), and our scaffold construction builds on [GGPT](https://github.com/ChenYutongTHU/GGPT). See the [code license](LICENSE), [third-party notices](notices/README.md), and [weight terms](CHECKPOINTS.md).

## Citation

If you find our repository useful, please consider giving it a star ⭐ and citing our work:
```bibtex
@inproceedings{rajic2026scaffold3d,
  title     = {Scaffold3D: SfM-Conditioned Pointmap Prediction for Multi-View 3D Reconstruction},
  author    = {Raji{\v{c}}, Frano and Chen, Yutong and Xu, Haofei and Pataki, Zador and Pollefeys, Marc and Tang, Siyu},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
