# torchrec-supa

TorchRec is a PyTorch domain library built to provide common sparsity and parallelism primitives needed for large-scale recommender systems (RecSys). TorchRec allows training and inference of models with large embedding tables sharded across many GPUs and powers many production RecSys models at Meta. For an introduction to TorchRec — its features, tutorials, and documentation — see the upstream [TorchRec repository](https://github.com/pytorch/torchrec).

**torchrec-supa** is the **SUPA** edition of TorchRec, adapted for the Biren SUPA architecture (BR2XX series GPUs).

## What's Different from Upstream

The SUPA support is additive: wherever the library assumes a CUDA-class runtime, a SUPA device is accepted too, so embedding-table training and inference run on Biren GPUs through the same code paths. No user-facing API changes.

* SUPA registered as a compute device and treated as an HBM-backed, GPU-like device by the sharding planner.
* Embedding kernels, communication ops, and train pipelines select the GPU path on SUPA devices.

## Requirements

* Biren SUPA GPU (BR2XX series)
* [torch-supa](https://github.com/BIRENSUPA/torch-supa) — PyTorch for SUPA, providing the SUPA runtime (`torch_supa`) and BCCL collective communications
* FBGEMM for SUPA — the SUPA build of FBGEMM is on its way to being open-sourced; until then it is available through the Biren software stack

## Status and Open Items

The adaptation covers single-/multi-device embedding-table training paths on SUPA. Open items:

* **Inference paths are unverified on SUPA.** The inference-side modules (`torchrec/inference/`) and quantized-inference paths have not been exercised on SUPA devices.

* **Planner bandwidth coefficients are CUDA placeholders.** The SUPA entries mirror the CUDA multipliers, are untested, and require further calibration against measured SUPA per-kernel throughput before sharding plans are trusted (see TODO in `torchrec/distributed/planner/constants.py`).
* **Quantized-inference table placement on SUPA is unverified.** `ParameterStorage.HBM` for SUPA assumes the quantized-inference TBE is device-resident like CUDA; if SUPA ends up using a host-side fallback this should be DDR (see TODO in `torchrec/distributed/types.py`).
* **QComm collective dtypes on BCCL are untested.** QComms compress all_to_all/reduce_scatter payloads to the selected dtype before the collective; BCCL's supported-dtype coverage needs verification, with a fallback branch mirroring the cpu/gloo path if it differs from NCCL (see TODO in `torchrec/distributed/fbgemm_qcomm_codec.py`).

## Installation

### From Source

**Generally, there isn't a need to build from source**. For most use cases, follow the [torch-supa](https://github.com/BIRENSUPA/torch-supa) setup instructions and use the Biren software stack. However, to build from source and to get the latest changes, do the following:

1. Install [PyTorch for SUPA](https://github.com/BIRENSUPA/torch-supa) (torch_supa runtime, including BCCL collective communications).

2. Clone torchrec-supa.
   ```
   git clone https://github.com/BIRENSUPA/torchrec-supa.git
   cd torchrec-supa
   ```

3. Install FBGEMM for SUPA. The SUPA build of FBGEMM is on its way to being open-sourced; until then it is available through the Biren software stack.

4. Install other requirements.
   ```
   pip install -r requirements.txt
   ```

5. Install torchrec-supa.
   ```
   python setup.py install develop
   ```

6. Test the installation.
   ```
   GPU mode

   torchx run -s local_cwd dist.ddp -j 1x2 --gpu 2 --script test_installation.py

   CPU Mode

   torchx run -s local_cwd dist.ddp -j 1x2 --script test_installation.py -- --cpu_only
   ```
   See [TorchX](https://pytorch.org/torchx/) for more information on launching distributed and remote jobs.

7. If you want to run a more complex example, please take a look at the upstream torchrec [DLRM example](https://github.com/facebookresearch/dlrm/blob/main/torchrec_dlrm/dlrm_main.py).

## Citation

If you're using TorchRec, please refer to BibTeX entry to cite this work:
```
@inproceedings{10.1145/3523227.3547387,
author = {Ivchenko, Dmytro and Van Der Staay, Dennis and Taylor, Colin and Liu, Xing and Feng, Will and Kindi, Rahul and Sudarshan, Anirudh and Sefati, Shahin},
title = {TorchRec: a PyTorch Domain Library for Recommendation Systems},
year = {2022},
isbn = {9781450392785},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3523227.3547387},
doi = {10.1145/3523227.3547387},
abstract = {Recommendation Systems (RecSys) comprise a large footprint of production-deployed AI today. The neural network-based recommender systems differ from deep learning models in other domains in using high-cardinality categorical sparse features that require large embedding tables to be trained. In this talk we introduce TorchRec, a PyTorch domain library for Recommendation Systems. This new library provides common sparsity and parallelism primitives, enabling researchers to build state-of-the-art personalization models and deploy them in production. In this talk we cover the building blocks of the TorchRec library including modeling primitives such as embedding bags and jagged tensors, optimized recommender system kernels powered by FBGEMM, a flexible sharder that supports a veriety of strategies for partitioning embedding tables, a planner that automatically generates optimized and performant sharding plans, support for GPU inference and common modeling modules for building recommender system models. TorchRec library is currently used to train large-scale recommender models at Meta. We will present how TorchRec helped Meta’s recommender system platform to transition from CPU asynchronous training to accelerator-based full-sync training.},
booktitle = {Proceedings of the 16th ACM Conference on Recommender Systems},
pages = {482–483},
numpages = {2},
keywords = {information retrieval, recommender systems},
location = {Seattle, WA, USA},
series = {RecSys '22}
}
```

## License and Legal Notices

- [LICENSE](LICENSE): BSD 3-Clause License, except for the third-party components listed in the notice below
- [Copyright Notice](Copyright_Notice.md)
- [Third-Party Open Source Software Notice](Third_Party_Open_Source_Software_Notice.md)

## Security

- [Security Policy](SECURITY.md) ([中文](SECURITY.zh.md))
