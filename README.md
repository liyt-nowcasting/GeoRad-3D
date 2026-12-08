# GeoRad-3D: Factorized Geometry Transport and Residual Radiometry for 3D Radar Nowcasting

Yiting Li, Zihan Zhou, Shengkai Chen, Jing Zhang, Jianyu Liang, Ka Wing Chui, Chen Chen, Fayao Liu, Yifang Yin, Shili Xiang

**NeurIPS 2026**

Official PyTorch implementation of GeoRad-3D.

![Overview of GeoRad-3D](assets/overview.png)

## Introduction

GeoRad-3D is a factorized forecasting head for volumetric radar nowcasting, built on the coherent Gaussian parcels of [STC-GS](https://github.com/Ziyeeee/STC-GS). It first transports parcel geometry with a height-conditioned shared field and parcel-wise corrections, then predicts a deterministic radiometry base and samples radiometric residuals around it with conditional flow matching, and finally aggregates the rendered futures with a base-anchored quantile summary in radar-product space.

## Installation

GeoRad-3D uses the same environment as STC-GS (Python 3.10, CUDA-enabled PyTorch, Mamba, and the radar Gaussian rasterizer). Set up that environment by following the [STC-GS installation](https://github.com/Ziyeeee/STC-GS#installation), then:

```bash
git clone https://github.com/liyt-nowcasting/GeoRad-3D.git
cd GeoRad-3D
pip install -r requirements.txt
```

See [docs/INSTALL.md](docs/INSTALL.md) for details.

## Datasets

We use the public [3D-NEXRAD](https://huggingface.co/datasets/Ziyeeee/3D-NEXRAD) dataset. Prepare the radar HDF5, split JSON, and Gaussian sequences by following the [STC-GS data preparation](https://github.com/Ziyeeee/STC-GS#dataset-extraction). See [docs/DATA.md](docs/DATA.md) for the data interface.

The TRRD dataset is not publicly available due to data-sharing restrictions.

## Training and Testing

Copy `configs/paths.example.sh`, fill in your data paths, and source it:

```bash
cp configs/paths.example.sh ../paths.local.sh
source ../paths.local.sh
```

Train the Hybrid initialization, then the complete model:

```bash
bash run.sh train hybrid
bash run.sh train georad3d
```

Evaluate:

```bash
bash run.sh test georad3d
```

Run `bash run.sh --help` for all options, including the ablation variants.

## Citation

```bibtex
@inproceedings{li2026georad3d,
  title     = {GeoRad-3D: Factorized Geometry Transport and Residual Radiometry for 3D Radar Nowcasting},
  author    = {Li, Yiting and Zhou, Zihan and Chen, Shengkai and Zhang, Jing and Liang, Jianyu and Chui, Ka Wing and Chen, Chen and Liu, Fayao and Yin, Yifang and Xiang, Shili},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Acknowledgements

This code builds on [STC-GS](https://github.com/Ziyeeee/STC-GS). Third-party sources and their licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

Released under the [MIT License](LICENSE).
