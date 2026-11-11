window.OBSERVATORY_DATA = {
  "schema_version": 1,
  "generation": {
    "title": "Eight requests, four slots",
    "recorded_date": "2026-11-10",
    "operator": "Rayaan Hasan",
    "branch": "feature/basic-gpu-inference",
    "evidence_commit": "a96927744dec2061fd0cad63bd080092b3ad4047",
    "tested_source": "Terminal transcript · build hash unavailable",
    "cache_layout": "Unverified for this run",
    "model": "Llama 3.2 1B Instruct",
    "precision": "BF16",
    "summary": {
      "batch_size": 4,
      "device": "NVIDIA GH200 120GB",
      "elapsed_ms": 1050.310741,
      "load_ms": 461.717089,
      "output_tokens": 544,
      "p95_total_ms": 1050.292853,
      "prefill": "serial",
      "requests": 8,
      "scheduler": "fixed_batch",
      "status": "completed",
      "tokens_per_second": 517.9419563795549
    },
    "prefill_timing": {
      "clock": "host_wall",
      "warmup_controlled": false
    },
    "requests": [
      {
        "id": 1,
        "queue_ms": 0.14,
        "ttft_ms": 47.77,
        "prefill_ms": 47.63,
        "total_ms": 82.73,
        "output_token_count": 8
      },
      {
        "id": 2,
        "queue_ms": 47.77,
        "ttft_ms": 50.26,
        "prefill_ms": 2.49,
        "total_ms": 550.74,
        "output_token_count": 128
      },
      {
        "id": 3,
        "queue_ms": 50.26,
        "ttft_ms": 52.72,
        "prefill_ms": 2.46,
        "total_ms": 82.79,
        "output_token_count": 8
      },
      {
        "id": 4,
        "queue_ms": 52.72,
        "ttft_ms": 55.21,
        "prefill_ms": 2.49,
        "total_ms": 550.77,
        "output_token_count": 128
      },
      {
        "id": 5,
        "queue_ms": 550.78,
        "ttft_ms": 553.24,
        "prefill_ms": 2.46,
        "total_ms": 581.37,
        "output_token_count": 8
      },
      {
        "id": 6,
        "queue_ms": 553.24,
        "ttft_ms": 555.7,
        "prefill_ms": 2.46,
        "total_ms": 1050.27,
        "output_token_count": 128
      },
      {
        "id": 7,
        "queue_ms": 555.7,
        "ttft_ms": 558.14,
        "prefill_ms": 2.44,
        "total_ms": 581.39,
        "output_token_count": 8
      },
      {
        "id": 8,
        "queue_ms": 558.14,
        "ttft_ms": 560.58,
        "prefill_ms": 2.44,
        "total_ms": 1050.29,
        "output_token_count": 128
      }
    ],
    "source_url": "https://github.com/AndrewYin04/llm-inference-engine/tree/a96927744dec2061fd0cad63bd080092b3ad4047/docs/validation-results/vista-fixed-batch-demo-20261110",
    "notes": [
      "Eight requests used the same short prompt, with alternating 8- and 128-token output limits.",
      "The timeline uses the terminal timing table rounded to 0.01 ms. Slot assignments are reconstructed from the fixed groups and are logical request slots.",
      "Decode spans include waits between steps. Prefill durations cover host wall-clock calls. The run did not isolate startup overhead.",
      "One scheduling smoke run. A separate eight-prompt transcript provides text output without request timings."
    ]
  },
  "text_sample": {
    "requests": [
      {
        "id": 1,
        "prompt": "What is the capital of France? Answer in one sentence.",
        "text": "The capital of France is Paris.",
        "output_token_count": 8,
        "finish_reason": "eos"
      },
      {
        "id": 2,
        "prompt": "Explain what a mutex does in two sentences.",
        "text": "A mutex, short for \"mutual exclusion,\" is a synchronization primitive that allows only one thread to access a shared resource at a time, preventing multiple threads from interfering with each other. By locking a mutex, a thread can ensure that its operations are atomic and thread-safe, preventing data corruption and other concurrency-related issues.",
        "output_token_count": 65,
        "finish_reason": "eos"
      },
      {
        "id": 3,
        "prompt": "What does CPU stand for? Answer briefly.",
        "text": "CPU stands for Central Processing Unit.",
        "output_token_count": 8,
        "finish_reason": "eos"
      },
      {
        "id": 4,
        "prompt": "Explain the difference between a CPU and a GPU in three sentences.",
        "text": "A CPU (Central Processing Unit) is the brain of a computer, responsible for executing instructions and performing calculations, while a GPU (Graphics Processing Unit) is a specialized electronic circuit designed to quickly manipulate and alter memory to accelerate the creation of images on a display device. In other words, a CPU is like a calculator, while a GPU is like a graphics artist, with the CPU handling general-purpose tasks and the GPU handling graphics and other computationally intensive tasks. This difference in function and design allows each to excel in its respective role, with the CPU handling tasks like video editing and scientific simulations, and the GPU handling tasks like gaming and ",
        "output_token_count": 128,
        "finish_reason": "length"
      },
      {
        "id": 5,
        "prompt": "What is 12 multiplied by 8? Answer briefly.",
        "text": "96.",
        "output_token_count": 3,
        "finish_reason": "eos"
      },
      {
        "id": 6,
        "prompt": "Explain why caching can improve program performance in three sentences.",
        "text": "Caching can improve program performance by reducing the time it takes to execute a series of repetitive tasks, such as database queries or file I/O operations, by storing the results of these operations in a temporary storage location. This allows the program to access the cached results instead of re-executing the entire operation, resulting in significant speedups. By reducing the number of times the program needs to access external resources, caching can also help to prevent the \"warm-up\" phase of an application, where the program needs to initialize and prepare for use, and can lead to faster overall system performance.",
        "output_token_count": 118,
        "finish_reason": "eos"
      },
      {
        "id": 7,
        "prompt": "What does RAM stand for? Answer briefly.",
        "text": "RAM stands for Random Access Memory.",
        "output_token_count": 8,
        "finish_reason": "eos"
      },
      {
        "id": 8,
        "prompt": "Explain a race condition and give a short example.",
        "text": "**What is a Race Condition?**\n\nA race condition is a situation in a concurrent programming or distributed system where the outcome of a program depends on the relative timing of the execution of multiple threads or processes. In other words, a race condition occurs when the order of execution of multiple threads or processes is not guaranteed, and the result of the program depends on the timing of their interactions.\n\n**Example:**\n\nSuppose we have two threads, `Thread A` and `Thread B`, that are executing concurrently. Thread A is incrementing a shared variable `count` every second, while Thread B is decrementing the same variable every second.",
        "output_token_count": 128,
        "finish_reason": "length"
      }
    ],
    "source_url": "https://github.com/AndrewYin04/llm-inference-engine/tree/a96927744dec2061fd0cad63bd080092b3ad4047/docs/validation-results/vista-midpoint-text-demo-20261110"
  },
  "attention": {
    "report": {
      "cases": [
        {
          "atol": 0.02,
          "attention_us": 12.876799702644348,
          "batch_size": 1,
          "cache_elements_checked": 536870912,
          "cache_layout": "fixed per-slot/layer K and V regions; all unused elements checked",
          "cache_mismatches": 0,
          "case": "single-16",
          "context_lengths": [
            16
          ],
          "kv_append_us": 2.5599999353289604,
          "layer": 0,
          "max_absolute_error": 0.0,
          "mean_absolute_error": 0.0,
          "output_values": 2048,
          "outside_tolerance": 0,
          "rtol": 0.02,
          "slots": [
            3
          ],
          "status": "passed"
        },
        {
          "atol": 0.02,
          "attention_us": 90.41919708251953,
          "batch_size": 1,
          "cache_elements_checked": 536870912,
          "cache_layout": "fixed per-slot/layer K and V regions; all unused elements checked",
          "cache_mismatches": 0,
          "case": "single-128",
          "context_lengths": [
            128
          ],
          "kv_append_us": 2.4159999564290047,
          "layer": 0,
          "max_absolute_error": 0.0,
          "mean_absolute_error": 0.0,
          "output_values": 2048,
          "outside_tolerance": 0,
          "rtol": 0.02,
          "slots": [
            3
          ],
          "status": "passed"
        },
        {
          "atol": 0.02,
          "attention_us": 354.6880006790161,
          "batch_size": 1,
          "cache_elements_checked": 536870912,
          "cache_layout": "fixed per-slot/layer K and V regions; all unused elements checked",
          "cache_mismatches": 0,
          "case": "single-512",
          "context_lengths": [
            512
          ],
          "kv_append_us": 2.372800000011921,
          "layer": 0,
          "max_absolute_error": 0.0,
          "mean_absolute_error": 0.0,
          "output_values": 2048,
          "outside_tolerance": 0,
          "rtol": 0.02,
          "slots": [
            3
          ],
          "status": "passed"
        },
        {
          "atol": 0.02,
          "attention_us": 1686.5711212158203,
          "batch_size": 1,
          "cache_elements_checked": 536870912,
          "cache_layout": "fixed per-slot/layer K and V regions; all unused elements checked",
          "cache_mismatches": 0,
          "case": "single-2047",
          "context_lengths": [
            2047
          ],
          "kv_append_us": 2.3711999878287315,
          "layer": 0,
          "max_absolute_error": 0.000244140625,
          "mean_absolute_error": 2.868473529815674e-07,
          "output_values": 2048,
          "outside_tolerance": 0,
          "rtol": 0.02,
          "slots": [
            3
          ],
          "status": "passed"
        },
        {
          "atol": 0.02,
          "attention_us": 1677.5264739990234,
          "batch_size": 4,
          "cache_elements_checked": 536870912,
          "cache_layout": "fixed per-slot/layer K and V regions; all unused elements checked",
          "cache_mismatches": 0,
          "case": "ragged-4",
          "context_lengths": [
            1,
            17,
            129,
            2047
          ],
          "kv_append_us": 2.44159996509552,
          "layer": 7,
          "max_absolute_error": 0.0,
          "mean_absolute_error": 0.0,
          "output_values": 8192,
          "outside_tolerance": 0,
          "rtol": 0.02,
          "slots": [
            3,
            8,
            13,
            2
          ],
          "status": "passed"
        },
        {
          "atol": 0.02,
          "attention_us": 1687.8320693969727,
          "batch_size": 16,
          "cache_elements_checked": 536870912,
          "cache_layout": "fixed per-slot/layer K and V regions; all unused elements checked",
          "cache_mismatches": 0,
          "case": "ragged-16",
          "context_lengths": [
            1,
            15,
            16,
            17,
            31,
            32,
            33,
            63,
            64,
            65,
            127,
            128,
            129,
            255,
            512,
            2047
          ],
          "kv_append_us": 2.587199956178665,
          "layer": 15,
          "max_absolute_error": 0.001953125,
          "mean_absolute_error": 4.323665052652359e-07,
          "output_values": 32768,
          "outside_tolerance": 0,
          "rtol": 0.02,
          "slots": [
            3,
            8,
            13,
            2,
            7,
            12,
            1,
            6,
            11,
            0,
            5,
            10,
            15,
            4,
            9,
            14
          ],
          "status": "passed"
        }
      ],
      "compute_capability": "9.0",
      "cuda_driver": 13010,
      "cuda_runtime": 12050,
      "device": "NVIDIA GH200 120GB",
      "fixture_version": 1,
      "iterations": 20,
      "model_weights_required": false,
      "reference": "independent CPU contiguous history, stable softmax, BF16 rounding",
      "scope": "model-free KV append and decode attention",
      "status": "passed",
      "timing": "CUDA-event mean over repeated resident-data operations; excludes transfers and CPU reference",
      "warmup_iterations": 3
    },
    "operator": "Tu Duong",
    "branch": "feature/tu-attention-checkpoint",
    "tested_commit": "a11d94a5c83526e88379064cb883252995573d50",
    "evidence_commit": "f32b6be5a52eb6294ad0609b36679093a4f2ecb8",
    "cache_layout": "Fixed 1 GiB KV cache",
    "report_sha256": "caeb4798f13777ce2acc15e8aba2c424b723e3f46f9baadf53152bf7c6446c93",
    "memcheck": "ERROR SUMMARY: 0 errors",
    "toolchain": "GCC 13.2.0 · CUDA 12.5",
    "source_url": "https://github.com/AndrewYin04/llm-inference-engine/tree/f32b6be5a52eb6294ad0609b36679093a4f2ecb8/docs/checkpoint-evidence/attention-20261110-142939",
    "notes": [
      "Synthetic component validation, separate from Rayaan’s full-model run and paged-cache branch.",
      "CUDA-event averages over 20 repetitions after 3 warmups; transfers, allocation and CPU reference are excluded.",
      "No optimization speedup or continuous-scheduling result has been measured.",
      "Memcheck success applies to the exercised cases; it is not a racecheck or exhaustive proof."
    ]
  }
};
