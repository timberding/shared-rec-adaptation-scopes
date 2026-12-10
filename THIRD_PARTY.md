# Third-party components

The LICENSE file applies to original study-specific code and documentation in this repository. It does not grant rights to third-party software or datasets.

The repository contains an SSD4Rec adapter and experiment code, not the upstream SSD4Rec implementation or its compiled Mamba and causal-convolution dependencies. The upstream project is https://github.com/ZhangYifeng1995/SSD4Rec; the experiment used commit bdbfe5193f3a6697bb6ee0699ab43386d80c6198. Obtain that implementation and its dependencies from their respective providers and follow their licenses. The included adapter is not a replacement implementation of BiSSD.

MEANTIME is used as a diagnostic baseline. Its third-party implementation is not redistributed; model-specific reruns require the corresponding upstream dependency.

Amazon Reviews and the Yelp Open Dataset are not included. Follow the data providers' current access and reuse terms. Bibliographic citations for the compared architectures are in the paper.

The original SASRec and GRU runs used Python 3.9 or later and PyTorch
2.7.1+cu118. LoRA + Time uses the SASRec training code and PyTorch's weight
parametrization API. The published rank-eight implementation is part of the
study code. The original SSD4Rec BiSSD environment used Python 3.10.15,
PyTorch 2.1.1+cu118, `mamba-ssm==2.2.2`, `causal-conv1d==1.4.0`,
`recbole==1.2.0`, and `transformers==4.46.3`.
