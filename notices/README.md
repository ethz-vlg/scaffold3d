# Third-party notices

The [Scaffold3D license](../LICENSE) does not replace upstream terms; [checkpoints](../CHECKPOINTS.md) have separate terms.

| Bundled source | Attribution and terms |
| --- | --- |
| CroCo, DUSt3R and MASt3R | NAVER and contributors; see the [CroCo](../croco/NOTICE), [DUSt3R](../dust3r/NOTICE) and [MASt3R](../mast3r/NOTICE) notices. |
| [SfM patch](../scripts/release/dependencies/scaffold3d-sfm.patch) and GGPT evaluation helpers | [GGPT](https://github.com/ChenYutongTHU/GGPT/tree/18b99d3319345d31a0223dffae9a4a640e997765), [MIT](GGPT-MIT.txt); this does not relicense its dependencies. |
| [Camera geometry](../ggpt_evaluation/utils/geometry.py) and [camera metrics](../ggpt_evaluation/utils/metric_camera.py) | Meta’s [VGGT](VGGT-LICENSE.txt) geometry and [PoseDiffusion](PoseDiffusion-VGGSfM-LICENSE.txt) metrics, and Jason Y. Zhang’s [RayDiffusion](RayDiffusion-LICENSE.txt) alignment via GGPT; see the [source mappings](SOURCE-MAPPINGS.md). |
| [Scene transforms](../ggpt_evaluation/utils/scene_alignment.py) | Extracted from MVTracker utility files carrying [SpatialTracker and CoTracker](SpatialTracker-LICENSE.txt) and [PIPS](PIPS-LICENSE.txt) credits. |
| [Pi3X training loss](../scripts/pi3x/loss.py) | Adapted from [Pi3](https://github.com/yyfz/Pi3/tree/97ae7a43296541859d3c55eae70481f561a6789f), including [MoGe](https://github.com/microsoft/MoGe/tree/6b8b43d) alignment helpers; see the [Pi3](Pi3-LICENSE.txt) and [MoGe](MoGe-LICENSE.txt) terms. |

Separately downloaded baselines, including VGGT and CAPA, retain their own licenses.
