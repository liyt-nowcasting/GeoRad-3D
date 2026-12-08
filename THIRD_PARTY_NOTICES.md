# Third-party sources

GeoRad-3D builds on the following research implementations. Their original
copyright notices and licensing terms remain applicable to the corresponding
components.

| Component | Use in this package | Original source |
| --- | --- | --- |
| STC-GS and GauMamba | Coherent Gaussian representation, temporal backbone, data interface, and inherited evaluation utilities | Ziye Wang, Yiran Qin, Lin Zeng, and Ruimao Zhang; [STC-GS](https://github.com/Ziyeeee/STC-GS), [paper](https://openreview.net/forum?id=Cjz9Xhm7sI). Upstream [MIT license](https://github.com/Ziyeeee/STC-GS/blob/main/LICENSE), copyright 2025 Ziye Wang; [included license text](licenses/STC-GS-MIT.txt). |
| 3D Gaussian Splatting | Geometry, graphics, loss, and filesystem utilities with retained Inria/GRAPHDECO headers | Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, and George Drettakis; [original implementation](https://github.com/graphdeco-inria/gaussian-splatting), [Gaussian-Splatting License](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md); [included license text](licenses/Gaussian-Splatting-License.md). |
| Radar Gaussian rasterizer | External CUDA rendering extension `diff_gaussian_rasterization_radar` | [Ziyeeee/diff-gaussian-rasterization-radar](https://github.com/Ziyeeee/diff-gaussian-rasterization-radar), derived from the GRAPHDECO rasterizer; [upstream license](https://github.com/Ziyeeee/diff-gaussian-rasterization-radar/blob/main/LICENSE.md). |
| Mamba | External state-space layers and fused kernels used by GauMamba | Albert Gu and Tri Dao; [state-spaces/mamba](https://github.com/state-spaces/mamba), [Apache-2.0 license](https://github.com/state-spaces/mamba/blob/main/LICENSE). |
| RAFT | Optical-flow code in `flow/core`, used during Gaussian extraction | Zachary Teed and Jia Deng; [princeton-vl/RAFT](https://github.com/princeton-vl/RAFT), [BSD-3-Clause license](https://github.com/princeton-vl/RAFT/blob/master/LICENSE); [included license text](licenses/RAFT-BSD-3-Clause.txt). |
| Optical-flow visualization | Retained color-wheel helper in `flow/core/utils/flow_viz.py` | [Tom Runia's implementation](https://github.com/tomrunia/OpticalFlow_Visualization); its original MIT notice is retained in the file. |
| Conditional flow matching | Minimal adaptation of the TorchCFM Gaussian-bridge utility in `common/cfm/cfm.py`, using the `ConditionalFlowMatcher` interface | [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) and Alex Tong and Kilian Fatras's [TorchCFM utility](https://github.com/atong01/conditional-flow-matching/blob/main/torchcfm/conditional_flow_matching.py). [Upstream MIT license](https://github.com/atong01/conditional-flow-matching/blob/main/LICENSE), copyright 2023 Alexander Tong; [included license text](licenses/TorchCFM-MIT.txt). |
| LPIPS | External perceptual metric; the radar-specific feature network is inherited from STC-GS | [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) and the STC-GS implementation above. |

External datasets and third-party weights are not redistributed here. Installation
and weight locations are documented in [docs/INSTALL.md](docs/INSTALL.md).

The files in `licenses/` are unchanged copies of the corresponding upstream
license texts. They apply to those components. The top-level [LICENSE](LICENSE)
covers the code original to GeoRad-3D and does not replace the upstream terms.
