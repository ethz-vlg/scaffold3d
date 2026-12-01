# Scaffold3D weights

Download the final predictor from [ethz-vlg/scaffold3d](https://huggingface.co/ethz-vlg/scaffold3d), or use this command from the repository root:

```bash
hf download ethz-vlg/scaffold3d scaffold3d.safetensors --revision 0e3cd910643df684255ff2319145a0b86d8fc02e --local-dir weights
```

For reconstruction and benchmarking, pass `--checkpoint weights/scaffold3d.safetensors`; to start a new fine-tuning run from these weights, pass `--pretrained weights/scaffold3d.safetensors`. The same repository also hosts the [paper metrics](https://huggingface.co/ethz-vlg/scaffold3d/tree/main/paper-results) and the [Rerun visualization](https://huggingface.co/ethz-vlg/scaffold3d/tree/main/rerun).

`scaffold3d.safetensors` contains the final predictor’s 1,106 tensors, byte-identical to the training checkpoint, without optimizer state or training arguments. The inference loader builds the model from the [final-stage configuration](configs/scaffold3d/final-stage.json) and requires every weight to match. To resume an interrupted training run, use that run’s optimizer checkpoint instead.

To evaluate your own fine-tune, pass its `checkpoint-final.pth` or compatible `.safetensors` weights to the same `--checkpoint` option.

The Scaffold3D predictor was fine-tuned from MASt3R. The [base weights](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric#license) carry [CC BY-NC-SA 4.0](mast3r/LICENSE) and additional [training-data terms](mast3r/CHECKPOINTS_NOTICE), including the Map-Free terms. The fine-tune does not grant commercial rights or waive those restrictions.

Table 1 uses the upstream Pow3R and Pi3X weights. We did not save the fine-tuned weights used in the appendix.
