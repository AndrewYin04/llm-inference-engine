# Third-party sources

`engine/engine.cu` and `engine/kernels.cu` adapt the BF16 model flow, cuBLAS projection layout, and attention implementation from [Tiny-vLLM at revision 06f41ab](https://github.com/jmaczan/tiny-vllm/tree/06f41ab1f5b7a0af390496011f87c6fc8db36b6a). Changes include model validation, resource ownership, the request interface, normalization, position rotation, a fixed cache slot per request, cache limits, and batch handling. The original Apache 2.0 license is retained in [third_party/LICENSES.txt](third_party/LICENSES.txt).

Prefill and decode share a position-aware attention path. Attention uses two passes with BF16 score and probability rounding for comparison with the eager reference.

`third_party/json.hpp` is the unmodified nlohmann JSON 3.12.0 header from that Tiny-vLLM revision. Its copyright and embedded notices remain intact. The [MIT license](https://github.com/nlohmann/json/blob/develop/LICENSE.MIT) is also retained in `third_party/LICENSES.txt`. The build uses this header directly and does not require the upstream Tiny-vLLM checkout.

CUDA and cuBLAS are external NVIDIA dependencies. Python package versions are pinned in `python/requirements.txt`. The selected Llama checkpoint is separately licensed by Meta and requires authorized access. Model weights are not included in this repository.
