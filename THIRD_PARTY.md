# Third-party sources

The `tiny-vllm` submodule remains an upstream reference at revision `06f41ab1f5b7a0af390496011f87c6fc8db36b6a`. The CUDA build uses the adapted local source.

`engine/kernels.cu` adapts the BF16 operations and attention implementation from [Tiny-vLLM at revision 06f41ab](https://github.com/jmaczan/tiny-vllm/tree/06f41ab1f5b7a0af390496011f87c6fc8db36b6a). Changes include normalization, position rotation, and a fixed cache slot per request. The original Apache 2.0 license is retained in [third_party/LICENSES.txt](third_party/LICENSES.txt).

Attention uses two passes with BF16 score and probability rounding. CUDA is an external NVIDIA dependency.
