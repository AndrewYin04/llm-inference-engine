window.OBSERVATORY_DATA = {
  "schema_version": 2,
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
      "This November 10 run timed the original attention kernel only; the fast kernel did not exist yet. The later GH200 fixture run times both kernels on the same six cases.",
      "Memcheck success applies to the exercised cases; it is not a racecheck or exhaustive proof."
    ]
  },
  "measured": {
    "provenance": {
      "run": "vista-1177672",
      "kernel_bench_run": "vista-1176854",
      "source_path": "results/vista-1177672",
      "source_url": "https://github.com/AndrewYin04/llm-inference-engine/tree/main/docs/validation-results/vista-gh200-20261128",
      "slurm_job": "1177672",
      "device": "NVIDIA GH200 120GB",
      "host": "c642-021.vista.tacc.utexas.edu",
      "commit": "a86e411d319e0832fbec6486e9278043288fc1f1",
      "tree_clean": true,
      "date_utc": "Sat Nov 28 08:43:56 PM UTC 2026",
      "engine_sha256": "0ebc63b7f919c6d2bbd80fae17996bdc55b2fa94734e881cae626163f164faea",
      "model": "Llama 3.2 1B Instruct",
      "precision": "BF16",
      "workload": {
        "requests": 64,
        "prompt_tokens": 7229,
        "output_tokens": 5571
      },
      "ignore_eos": true,
      "repeats": 3,
      "seed": 37
    },
    "replays": [
      {
        "key": "fixed-original",
        "policy": "fixed",
        "engine": "original",
        "config": "fixed-naive",
        "repeat": 1,
        "repeats": 3,
        "file": "ladder-fixed-naive-r1.jsonl",
        "summary": {
          "device": "NVIDIA GH200 120GB",
          "scheduler": "fixed_batch",
          "batch_size": 16,
          "requests": 64,
          "output_tokens": 5571,
          "tokens_per_second": 639.38,
          "elapsed_ms": 8713.07,
          "p50_total_ms": 5117.21,
          "p95_total_ms": 8369.7,
          "p95_ttft_ms": 6997.98,
          "decode_steps": 872,
          "slot_occupancy": 0.3947,
          "mean_decode_batch": 6.315,
          "prefill": "serial",
          "prefill_calls": 64,
          "engine": {
            "attention": "naive",
            "cuda_graphs": false,
            "fused_norm": false,
            "gemm": "separate",
            "op_timing": false,
            "output": "cpu"
          }
        },
        "requests": [
          {
            "id": 0,
            "arrival_ms": 0.0,
            "admitted_ms": 1.12,
            "first_token_ms": 7.25,
            "finished_ms": 747.08,
            "prefill_ms": 6.13,
            "output_token_count": 68,
            "finish_reason": "length"
          },
          {
            "id": 1,
            "arrival_ms": 0.0,
            "admitted_ms": 7.25,
            "first_token_ms": 14.84,
            "finished_ms": 817.18,
            "prefill_ms": 7.59,
            "output_token_count": 75,
            "finish_reason": "length"
          },
          {
            "id": 2,
            "arrival_ms": 0.0,
            "admitted_ms": 14.84,
            "first_token_ms": 27.33,
            "finished_ms": 1337.87,
            "prefill_ms": 12.49,
            "output_token_count": 126,
            "finish_reason": "length"
          },
          {
            "id": 3,
            "arrival_ms": 0.0,
            "admitted_ms": 27.33,
            "first_token_ms": 29.94,
            "finished_ms": 480.36,
            "prefill_ms": 2.61,
            "output_token_count": 41,
            "finish_reason": "length"
          },
          {
            "id": 4,
            "arrival_ms": 0.0,
            "admitted_ms": 29.94,
            "first_token_ms": 35.97,
            "finished_ms": 697.51,
            "prefill_ms": 6.03,
            "output_token_count": 63,
            "finish_reason": "length"
          },
          {
            "id": 5,
            "arrival_ms": 0.0,
            "admitted_ms": 35.97,
            "first_token_ms": 47.67,
            "finished_ms": 2470.84,
            "prefill_ms": 11.7,
            "output_token_count": 231,
            "finish_reason": "length"
          },
          {
            "id": 6,
            "arrival_ms": 0.0,
            "admitted_ms": 47.67,
            "first_token_ms": 59.37,
            "finished_ms": 1091.78,
            "prefill_ms": 11.7,
            "output_token_count": 102,
            "finish_reason": "length"
          },
          {
            "id": 7,
            "arrival_ms": 0.0,
            "admitted_ms": 59.37,
            "first_token_ms": 61.81,
            "finished_ms": 460.41,
            "prefill_ms": 2.44,
            "output_token_count": 39,
            "finish_reason": "length"
          },
          {
            "id": 8,
            "arrival_ms": 0.0,
            "admitted_ms": 61.81,
            "first_token_ms": 64.42,
            "finished_ms": 520.33,
            "prefill_ms": 2.61,
            "output_token_count": 45,
            "finish_reason": "length"
          },
          {
            "id": 9,
            "arrival_ms": 0.0,
            "admitted_ms": 64.42,
            "first_token_ms": 67.02,
            "finished_ms": 2510.98,
            "prefill_ms": 2.6,
            "output_token_count": 237,
            "finish_reason": "length"
          },
          {
            "id": 10,
            "arrival_ms": 0.0,
            "admitted_ms": 67.02,
            "first_token_ms": 69.57,
            "finished_ms": 807.28,
            "prefill_ms": 2.54,
            "output_token_count": 74,
            "finish_reason": "length"
          },
          {
            "id": 11,
            "arrival_ms": 0.0,
            "admitted_ms": 69.57,
            "first_token_ms": 72.27,
            "finished_ms": 252.81,
            "prefill_ms": 2.7,
            "output_token_count": 18,
            "finish_reason": "length"
          },
          {
            "id": 12,
            "arrival_ms": 0.0,
            "admitted_ms": 72.27,
            "first_token_ms": 74.79,
            "finished_ms": 202.78,
            "prefill_ms": 2.51,
            "output_token_count": 13,
            "finish_reason": "length"
          },
          {
            "id": 13,
            "arrival_ms": 0.0,
            "admitted_ms": 74.79,
            "first_token_ms": 77.52,
            "finished_ms": 1061.28,
            "prefill_ms": 2.73,
            "output_token_count": 99,
            "finish_reason": "length"
          },
          {
            "id": 14,
            "arrival_ms": 0.0,
            "admitted_ms": 77.53,
            "first_token_ms": 79.95,
            "finished_ms": 530.14,
            "prefill_ms": 2.43,
            "output_token_count": 46,
            "finish_reason": "length"
          },
          {
            "id": 15,
            "arrival_ms": 0.0,
            "admitted_ms": 79.96,
            "first_token_ms": 82.44,
            "finished_ms": 1347.91,
            "prefill_ms": 2.49,
            "output_token_count": 127,
            "finish_reason": "length"
          },
          {
            "id": 16,
            "arrival_ms": 0.0,
            "admitted_ms": 2511.02,
            "first_token_ms": 2514.05,
            "finished_ms": 3170.03,
            "prefill_ms": 3.04,
            "output_token_count": 59,
            "finish_reason": "length"
          },
          {
            "id": 17,
            "arrival_ms": 0.0,
            "admitted_ms": 2514.06,
            "first_token_ms": 2517.07,
            "finished_ms": 4901.99,
            "prefill_ms": 3.02,
            "output_token_count": 218,
            "finish_reason": "length"
          },
          {
            "id": 18,
            "arrival_ms": 0.0,
            "admitted_ms": 2517.07,
            "first_token_ms": 2519.53,
            "finished_ms": 3324.99,
            "prefill_ms": 2.46,
            "output_token_count": 74,
            "finish_reason": "length"
          },
          {
            "id": 19,
            "arrival_ms": 0.0,
            "admitted_ms": 2519.53,
            "first_token_ms": 2522.49,
            "finished_ms": 3242.54,
            "prefill_ms": 2.96,
            "output_token_count": 66,
            "finish_reason": "length"
          },
          {
            "id": 20,
            "arrival_ms": 0.0,
            "admitted_ms": 2522.49,
            "first_token_ms": 2536.17,
            "finished_ms": 3159.66,
            "prefill_ms": 13.68,
            "output_token_count": 58,
            "finish_reason": "length"
          },
          {
            "id": 21,
            "arrival_ms": 0.0,
            "admitted_ms": 2536.17,
            "first_token_ms": 2538.99,
            "finished_ms": 5117.21,
            "prefill_ms": 2.82,
            "output_token_count": 249,
            "finish_reason": "length"
          },
          {
            "id": 22,
            "arrival_ms": 0.0,
            "admitted_ms": 2538.99,
            "first_token_ms": 2541.84,
            "finished_ms": 2739.26,
            "prefill_ms": 2.85,
            "output_token_count": 16,
            "finish_reason": "length"
          },
          {
            "id": 23,
            "arrival_ms": 0.0,
            "admitted_ms": 2541.84,
            "first_token_ms": 2544.33,
            "finished_ms": 2708.21,
            "prefill_ms": 2.48,
            "output_token_count": 13,
            "finish_reason": "length"
          },
          {
            "id": 24,
            "arrival_ms": 0.0,
            "admitted_ms": 2544.33,
            "first_token_ms": 2547.17,
            "finished_ms": 3117.79,
            "prefill_ms": 2.84,
            "output_token_count": 54,
            "finish_reason": "length"
          },
          {
            "id": 25,
            "arrival_ms": 0.0,
            "admitted_ms": 2547.17,
            "first_token_ms": 2558.58,
            "finished_ms": 3889.21,
            "prefill_ms": 11.41,
            "output_token_count": 127,
            "finish_reason": "length"
          },
          {
            "id": 26,
            "arrival_ms": 0.0,
            "admitted_ms": 2558.58,
            "first_token_ms": 2561.08,
            "finished_ms": 2749.27,
            "prefill_ms": 2.49,
            "output_token_count": 17,
            "finish_reason": "length"
          },
          {
            "id": 27,
            "arrival_ms": 0.0,
            "admitted_ms": 2561.08,
            "first_token_ms": 2563.89,
            "finished_ms": 2830.35,
            "prefill_ms": 2.81,
            "output_token_count": 25,
            "finish_reason": "length"
          },
          {
            "id": 28,
            "arrival_ms": 0.0,
            "admitted_ms": 2563.89,
            "first_token_ms": 2566.65,
            "finished_ms": 3459.72,
            "prefill_ms": 2.76,
            "output_token_count": 87,
            "finish_reason": "length"
          },
          {
            "id": 29,
            "arrival_ms": 0.0,
            "admitted_ms": 2566.66,
            "first_token_ms": 2581.11,
            "finished_ms": 4824.12,
            "prefill_ms": 14.46,
            "output_token_count": 207,
            "finish_reason": "length"
          },
          {
            "id": 30,
            "arrival_ms": 0.0,
            "admitted_ms": 2581.11,
            "first_token_ms": 2583.59,
            "finished_ms": 2779.73,
            "prefill_ms": 2.47,
            "output_token_count": 20,
            "finish_reason": "length"
          },
          {
            "id": 31,
            "arrival_ms": 0.0,
            "admitted_ms": 2583.59,
            "first_token_ms": 2586.24,
            "finished_ms": 3596.76,
            "prefill_ms": 2.65,
            "output_token_count": 100,
            "finish_reason": "length"
          },
          {
            "id": 32,
            "arrival_ms": 0.0,
            "admitted_ms": 5117.24,
            "first_token_ms": 5120.05,
            "finished_ms": 5992.98,
            "prefill_ms": 2.8,
            "output_token_count": 78,
            "finish_reason": "length"
          },
          {
            "id": 33,
            "arrival_ms": 0.0,
            "admitted_ms": 5120.05,
            "first_token_ms": 5123.05,
            "finished_ms": 6146.03,
            "prefill_ms": 3.01,
            "output_token_count": 93,
            "finish_reason": "length"
          },
          {
            "id": 34,
            "arrival_ms": 0.0,
            "admitted_ms": 5123.05,
            "first_token_ms": 5136.11,
            "finished_ms": 6475.26,
            "prefill_ms": 13.06,
            "output_token_count": 125,
            "finish_reason": "length"
          },
          {
            "id": 35,
            "arrival_ms": 0.0,
            "admitted_ms": 5136.11,
            "first_token_ms": 5138.82,
            "finished_ms": 6340.94,
            "prefill_ms": 2.71,
            "output_token_count": 112,
            "finish_reason": "length"
          },
          {
            "id": 36,
            "arrival_ms": 0.0,
            "admitted_ms": 5138.82,
            "first_token_ms": 5141.26,
            "finished_ms": 5811.05,
            "prefill_ms": 2.44,
            "output_token_count": 60,
            "finish_reason": "length"
          },
          {
            "id": 37,
            "arrival_ms": 0.0,
            "admitted_ms": 5141.27,
            "first_token_ms": 5147.68,
            "finished_ms": 5276.61,
            "prefill_ms": 6.42,
            "output_token_count": 8,
            "finish_reason": "length"
          },
          {
            "id": 38,
            "arrival_ms": 0.0,
            "admitted_ms": 5147.69,
            "first_token_ms": 5158.6,
            "finished_ms": 6207.34,
            "prefill_ms": 10.91,
            "output_token_count": 99,
            "finish_reason": "length"
          },
          {
            "id": 39,
            "arrival_ms": 0.0,
            "admitted_ms": 5158.6,
            "first_token_ms": 5161.2,
            "finished_ms": 5534.99,
            "prefill_ms": 2.59,
            "output_token_count": 33,
            "finish_reason": "length"
          },
          {
            "id": 40,
            "arrival_ms": 0.0,
            "admitted_ms": 5161.2,
            "first_token_ms": 5163.85,
            "finished_ms": 6928.35,
            "prefill_ms": 2.65,
            "output_token_count": 204,
            "finish_reason": "length"
          },
          {
            "id": 41,
            "arrival_ms": 0.0,
            "admitted_ms": 5163.85,
            "first_token_ms": 5166.29,
            "finished_ms": 5780.78,
            "prefill_ms": 2.45,
            "output_token_count": 57,
            "finish_reason": "length"
          },
          {
            "id": 42,
            "arrival_ms": 0.0,
            "admitted_ms": 5166.3,
            "first_token_ms": 5169.03,
            "finished_ms": 5902.27,
            "prefill_ms": 2.74,
            "output_token_count": 69,
            "finish_reason": "length"
          },
          {
            "id": 43,
            "arrival_ms": 0.0,
            "admitted_ms": 5169.03,
            "first_token_ms": 5171.47,
            "finished_ms": 5608.15,
            "prefill_ms": 2.44,
            "output_token_count": 40,
            "finish_reason": "length"
          },
          {
            "id": 44,
            "arrival_ms": 0.0,
            "admitted_ms": 5171.47,
            "first_token_ms": 5184.04,
            "finished_ms": 5628.86,
            "prefill_ms": 12.57,
            "output_token_count": 42,
            "finish_reason": "length"
          },
          {
            "id": 45,
            "arrival_ms": 0.0,
            "admitted_ms": 5184.04,
            "first_token_ms": 5195.45,
            "finished_ms": 5639.17,
            "prefill_ms": 11.41,
            "output_token_count": 43,
            "finish_reason": "length"
          },
          {
            "id": 46,
            "arrival_ms": 0.0,
            "admitted_ms": 5195.45,
            "first_token_ms": 5203.17,
            "finished_ms": 5679.67,
            "prefill_ms": 7.72,
            "output_token_count": 47,
            "finish_reason": "length"
          },
          {
            "id": 47,
            "arrival_ms": 0.0,
            "admitted_ms": 5203.17,
            "first_token_ms": 5205.71,
            "finished_ms": 6891.34,
            "prefill_ms": 2.54,
            "output_token_count": 198,
            "finish_reason": "length"
          },
          {
            "id": 48,
            "arrival_ms": 0.0,
            "admitted_ms": 6928.38,
            "first_token_ms": 6943.66,
            "finished_ms": 8369.68,
            "prefill_ms": 15.28,
            "output_token_count": 124,
            "finish_reason": "length"
          },
          {
            "id": 49,
            "arrival_ms": 0.0,
            "admitted_ms": 6943.66,
            "first_token_ms": 6946.13,
            "finished_ms": 7297.84,
            "prefill_ms": 2.47,
            "output_token_count": 27,
            "finish_reason": "length"
          },
          {
            "id": 50,
            "arrival_ms": 0.0,
            "admitted_ms": 6946.13,
            "first_token_ms": 6948.56,
            "finished_ms": 7127.98,
            "prefill_ms": 2.43,
            "output_token_count": 11,
            "finish_reason": "length"
          },
          {
            "id": 51,
            "arrival_ms": 0.0,
            "admitted_ms": 6948.56,
            "first_token_ms": 6951.17,
            "finished_ms": 7864.89,
            "prefill_ms": 2.6,
            "output_token_count": 79,
            "finish_reason": "length"
          },
          {
            "id": 52,
            "arrival_ms": 0.0,
            "admitted_ms": 6951.17,
            "first_token_ms": 6953.61,
            "finished_ms": 8369.7,
            "prefill_ms": 2.44,
            "output_token_count": 124,
            "finish_reason": "length"
          },
          {
            "id": 53,
            "arrival_ms": 0.0,
            "admitted_ms": 6953.61,
            "first_token_ms": 6964.71,
            "finished_ms": 7615.39,
            "prefill_ms": 11.09,
            "output_token_count": 56,
            "finish_reason": "length"
          },
          {
            "id": 54,
            "arrival_ms": 0.0,
            "admitted_ms": 6964.71,
            "first_token_ms": 6967.3,
            "finished_ms": 7753.88,
            "prefill_ms": 2.59,
            "output_token_count": 69,
            "finish_reason": "length"
          },
          {
            "id": 55,
            "arrival_ms": 0.0,
            "admitted_ms": 6967.3,
            "first_token_ms": 6969.73,
            "finished_ms": 7286.65,
            "prefill_ms": 2.43,
            "output_token_count": 26,
            "finish_reason": "length"
          },
          {
            "id": 56,
            "arrival_ms": 0.0,
            "admitted_ms": 6969.73,
            "first_token_ms": 6980.18,
            "finished_ms": 8055.24,
            "prefill_ms": 10.45,
            "output_token_count": 96,
            "finish_reason": "length"
          },
          {
            "id": 57,
            "arrival_ms": 0.0,
            "admitted_ms": 6980.18,
            "first_token_ms": 6982.61,
            "finished_ms": 8713.04,
            "prefill_ms": 2.43,
            "output_token_count": 186,
            "finish_reason": "length"
          },
          {
            "id": 58,
            "arrival_ms": 0.0,
            "admitted_ms": 6982.62,
            "first_token_ms": 6985.22,
            "finished_ms": 8133.71,
            "prefill_ms": 2.6,
            "output_token_count": 103,
            "finish_reason": "length"
          },
          {
            "id": 59,
            "arrival_ms": 0.0,
            "admitted_ms": 6985.23,
            "first_token_ms": 6988.09,
            "finished_ms": 8476.54,
            "prefill_ms": 2.87,
            "output_token_count": 143,
            "finish_reason": "length"
          },
          {
            "id": 60,
            "arrival_ms": 0.0,
            "admitted_ms": 6988.1,
            "first_token_ms": 6997.98,
            "finished_ms": 7582.26,
            "prefill_ms": 9.88,
            "output_token_count": 53,
            "finish_reason": "length"
          },
          {
            "id": 61,
            "arrival_ms": 0.0,
            "admitted_ms": 6997.98,
            "first_token_ms": 7011.85,
            "finished_ms": 8077.84,
            "prefill_ms": 13.87,
            "output_token_count": 98,
            "finish_reason": "length"
          },
          {
            "id": 62,
            "arrival_ms": 0.0,
            "admitted_ms": 7011.85,
            "first_token_ms": 7014.54,
            "finished_ms": 8594.47,
            "prefill_ms": 2.68,
            "output_token_count": 164,
            "finish_reason": "length"
          },
          {
            "id": 63,
            "arrival_ms": 0.0,
            "admitted_ms": 7014.54,
            "first_token_ms": 7016.89,
            "finished_ms": 8212.17,
            "prefill_ms": 2.35,
            "output_token_count": 110,
            "finish_reason": "length"
          }
        ]
      },
      {
        "key": "continuous-original",
        "policy": "continuous",
        "engine": "original",
        "config": "continuous-naive",
        "repeat": 2,
        "repeats": 3,
        "file": "ladder-continuous-naive-r2.jsonl",
        "summary": {
          "device": "NVIDIA GH200 120GB",
          "scheduler": "continuous_batch",
          "batch_size": 16,
          "requests": 64,
          "output_tokens": 5571,
          "tokens_per_second": 1123.68,
          "elapsed_ms": 4957.83,
          "p50_total_ms": 2545.4,
          "p95_total_ms": 4803.57,
          "p95_ttft_ms": 3198.34,
          "decode_steps": 420,
          "slot_occupancy": 0.8195,
          "mean_decode_batch": 13.112,
          "prefill": "serial",
          "prefill_calls": 64,
          "engine": {
            "attention": "naive",
            "cuda_graphs": false,
            "fused_norm": false,
            "gemm": "separate",
            "op_timing": false,
            "output": "cpu"
          }
        },
        "requests": [
          {
            "id": 0,
            "arrival_ms": 0.0,
            "admitted_ms": 1.38,
            "first_token_ms": 7.53,
            "finished_ms": 816.36,
            "prefill_ms": 6.15,
            "output_token_count": 68,
            "finish_reason": "length"
          },
          {
            "id": 1,
            "arrival_ms": 0.0,
            "admitted_ms": 7.53,
            "first_token_ms": 15.1,
            "finished_ms": 897.07,
            "prefill_ms": 7.57,
            "output_token_count": 75,
            "finish_reason": "length"
          },
          {
            "id": 2,
            "arrival_ms": 0.0,
            "admitted_ms": 15.1,
            "first_token_ms": 27.78,
            "finished_ms": 1557.48,
            "prefill_ms": 12.67,
            "output_token_count": 126,
            "finish_reason": "length"
          },
          {
            "id": 3,
            "arrival_ms": 0.0,
            "admitted_ms": 27.78,
            "first_token_ms": 30.39,
            "finished_ms": 498.46,
            "prefill_ms": 2.61,
            "output_token_count": 41,
            "finish_reason": "length"
          },
          {
            "id": 4,
            "arrival_ms": 0.0,
            "admitted_ms": 30.39,
            "first_token_ms": 36.39,
            "finished_ms": 760.1,
            "prefill_ms": 6.0,
            "output_token_count": 63,
            "finish_reason": "length"
          },
          {
            "id": 5,
            "arrival_ms": 0.0,
            "admitted_ms": 44.85,
            "first_token_ms": 56.56,
            "finished_ms": 3022.85,
            "prefill_ms": 11.71,
            "output_token_count": 231,
            "finish_reason": "length"
          },
          {
            "id": 6,
            "arrival_ms": 0.0,
            "admitted_ms": 56.57,
            "first_token_ms": 68.23,
            "finished_ms": 1252.99,
            "prefill_ms": 11.66,
            "output_token_count": 102,
            "finish_reason": "length"
          },
          {
            "id": 7,
            "arrival_ms": 0.0,
            "admitted_ms": 68.23,
            "first_token_ms": 70.69,
            "finished_ms": 485.06,
            "prefill_ms": 2.46,
            "output_token_count": 39,
            "finish_reason": "length"
          },
          {
            "id": 8,
            "arrival_ms": 0.0,
            "admitted_ms": 70.69,
            "first_token_ms": 73.29,
            "finished_ms": 555.85,
            "prefill_ms": 2.6,
            "output_token_count": 45,
            "finish_reason": "length"
          },
          {
            "id": 9,
            "arrival_ms": 0.0,
            "admitted_ms": 73.29,
            "first_token_ms": 75.88,
            "finished_ms": 3118.46,
            "prefill_ms": 2.59,
            "output_token_count": 237,
            "finish_reason": "length"
          },
          {
            "id": 10,
            "arrival_ms": 0.0,
            "admitted_ms": 75.88,
            "first_token_ms": 78.43,
            "finished_ms": 897.09,
            "prefill_ms": 2.55,
            "output_token_count": 74,
            "finish_reason": "length"
          },
          {
            "id": 11,
            "arrival_ms": 0.0,
            "admitted_ms": 78.43,
            "first_token_ms": 81.12,
            "finished_ms": 260.03,
            "prefill_ms": 2.7,
            "output_token_count": 18,
            "finish_reason": "length"
          },
          {
            "id": 12,
            "arrival_ms": 0.0,
            "admitted_ms": 81.13,
            "first_token_ms": 83.65,
            "finished_ms": 207.82,
            "prefill_ms": 2.53,
            "output_token_count": 13,
            "finish_reason": "length"
          },
          {
            "id": 13,
            "arrival_ms": 0.0,
            "admitted_ms": 83.66,
            "first_token_ms": 86.38,
            "finished_ms": 1213.75,
            "prefill_ms": 2.73,
            "output_token_count": 99,
            "finish_reason": "length"
          },
          {
            "id": 14,
            "arrival_ms": 0.0,
            "admitted_ms": 86.38,
            "first_token_ms": 88.82,
            "finished_ms": 580.48,
            "prefill_ms": 2.43,
            "output_token_count": 46,
            "finish_reason": "length"
          },
          {
            "id": 15,
            "arrival_ms": 0.0,
            "admitted_ms": 88.82,
            "first_token_ms": 91.32,
            "finished_ms": 1591.86,
            "prefill_ms": 2.5,
            "output_token_count": 127,
            "finish_reason": "length"
          },
          {
            "id": 16,
            "arrival_ms": 0.0,
            "admitted_ms": 207.93,
            "first_token_ms": 211.01,
            "finished_ms": 861.51,
            "prefill_ms": 3.08,
            "output_token_count": 59,
            "finish_reason": "length"
          },
          {
            "id": 17,
            "arrival_ms": 0.0,
            "admitted_ms": 260.11,
            "first_token_ms": 263.17,
            "finished_ms": 3086.95,
            "prefill_ms": 3.06,
            "output_token_count": 218,
            "finish_reason": "length"
          },
          {
            "id": 18,
            "arrival_ms": 0.0,
            "admitted_ms": 485.14,
            "first_token_ms": 487.67,
            "finished_ms": 1390.16,
            "prefill_ms": 2.53,
            "output_token_count": 74,
            "finish_reason": "length"
          },
          {
            "id": 19,
            "arrival_ms": 0.0,
            "admitted_ms": 498.55,
            "first_token_ms": 501.58,
            "finished_ms": 1293.87,
            "prefill_ms": 3.02,
            "output_token_count": 66,
            "finish_reason": "length"
          },
          {
            "id": 20,
            "arrival_ms": 0.0,
            "admitted_ms": 555.93,
            "first_token_ms": 569.65,
            "finished_ms": 1253.01,
            "prefill_ms": 13.72,
            "output_token_count": 58,
            "finish_reason": "length"
          },
          {
            "id": 21,
            "arrival_ms": 0.0,
            "admitted_ms": 580.57,
            "first_token_ms": 583.43,
            "finished_ms": 3930.31,
            "prefill_ms": 2.87,
            "output_token_count": 249,
            "finish_reason": "length"
          },
          {
            "id": 22,
            "arrival_ms": 0.0,
            "admitted_ms": 760.18,
            "first_token_ms": 763.09,
            "finished_ms": 944.66,
            "prefill_ms": 2.91,
            "output_token_count": 16,
            "finish_reason": "length"
          },
          {
            "id": 23,
            "arrival_ms": 0.0,
            "admitted_ms": 816.44,
            "first_token_ms": 818.98,
            "finished_ms": 970.0,
            "prefill_ms": 2.54,
            "output_token_count": 13,
            "finish_reason": "length"
          },
          {
            "id": 24,
            "arrival_ms": 0.0,
            "admitted_ms": 861.59,
            "first_token_ms": 864.47,
            "finished_ms": 1538.68,
            "prefill_ms": 2.88,
            "output_token_count": 54,
            "finish_reason": "length"
          },
          {
            "id": 25,
            "arrival_ms": 0.0,
            "admitted_ms": 897.16,
            "first_token_ms": 908.61,
            "finished_ms": 2545.37,
            "prefill_ms": 11.45,
            "output_token_count": 127,
            "finish_reason": "length"
          },
          {
            "id": 26,
            "arrival_ms": 0.0,
            "admitted_ms": 908.61,
            "first_token_ms": 911.11,
            "finished_ms": 1097.6,
            "prefill_ms": 2.5,
            "output_token_count": 17,
            "finish_reason": "length"
          },
          {
            "id": 27,
            "arrival_ms": 0.0,
            "admitted_ms": 944.74,
            "first_token_ms": 947.58,
            "finished_ms": 1238.94,
            "prefill_ms": 2.84,
            "output_token_count": 25,
            "finish_reason": "length"
          },
          {
            "id": 28,
            "arrival_ms": 0.0,
            "admitted_ms": 970.08,
            "first_token_ms": 972.87,
            "finished_ms": 2055.83,
            "prefill_ms": 2.79,
            "output_token_count": 87,
            "finish_reason": "length"
          },
          {
            "id": 29,
            "arrival_ms": 0.0,
            "admitted_ms": 1097.69,
            "first_token_ms": 1112.2,
            "finished_ms": 3957.61,
            "prefill_ms": 14.52,
            "output_token_count": 207,
            "finish_reason": "length"
          },
          {
            "id": 30,
            "arrival_ms": 0.0,
            "admitted_ms": 1213.84,
            "first_token_ms": 1216.36,
            "finished_ms": 1464.29,
            "prefill_ms": 2.52,
            "output_token_count": 20,
            "finish_reason": "length"
          },
          {
            "id": 31,
            "arrival_ms": 0.0,
            "admitted_ms": 1239.01,
            "first_token_ms": 1241.71,
            "finished_ms": 2545.4,
            "prefill_ms": 2.7,
            "output_token_count": 100,
            "finish_reason": "length"
          },
          {
            "id": 32,
            "arrival_ms": 0.0,
            "admitted_ms": 1253.08,
            "first_token_ms": 1255.91,
            "finished_ms": 2242.96,
            "prefill_ms": 2.83,
            "output_token_count": 78,
            "finish_reason": "length"
          },
          {
            "id": 33,
            "arrival_ms": 0.0,
            "admitted_ms": 1255.91,
            "first_token_ms": 1258.91,
            "finished_ms": 2453.86,
            "prefill_ms": 3.0,
            "output_token_count": 93,
            "finish_reason": "length"
          },
          {
            "id": 34,
            "arrival_ms": 0.0,
            "admitted_ms": 1293.96,
            "first_token_ms": 1307.15,
            "finished_ms": 2981.11,
            "prefill_ms": 13.19,
            "output_token_count": 125,
            "finish_reason": "length"
          },
          {
            "id": 35,
            "arrival_ms": 0.0,
            "admitted_ms": 1390.24,
            "first_token_ms": 1392.98,
            "finished_ms": 2891.92,
            "prefill_ms": 2.74,
            "output_token_count": 112,
            "finish_reason": "length"
          },
          {
            "id": 36,
            "arrival_ms": 0.0,
            "admitted_ms": 1464.38,
            "first_token_ms": 1466.86,
            "finished_ms": 2214.64,
            "prefill_ms": 2.48,
            "output_token_count": 60,
            "finish_reason": "length"
          },
          {
            "id": 37,
            "arrival_ms": 0.0,
            "admitted_ms": 1538.76,
            "first_token_ms": 1545.24,
            "finished_ms": 1640.99,
            "prefill_ms": 6.48,
            "output_token_count": 8,
            "finish_reason": "length"
          },
          {
            "id": 38,
            "arrival_ms": 0.0,
            "admitted_ms": 1557.57,
            "first_token_ms": 1568.38,
            "finished_ms": 2891.94,
            "prefill_ms": 10.82,
            "output_token_count": 99,
            "finish_reason": "length"
          },
          {
            "id": 39,
            "arrival_ms": 0.0,
            "admitted_ms": 1591.94,
            "first_token_ms": 1594.58,
            "finished_ms": 1978.57,
            "prefill_ms": 2.64,
            "output_token_count": 33,
            "finish_reason": "length"
          },
          {
            "id": 40,
            "arrival_ms": 0.0,
            "admitted_ms": 1641.07,
            "first_token_ms": 1643.76,
            "finished_ms": 4400.25,
            "prefill_ms": 2.69,
            "output_token_count": 204,
            "finish_reason": "length"
          },
          {
            "id": 41,
            "arrival_ms": 0.0,
            "admitted_ms": 1978.65,
            "first_token_ms": 1981.16,
            "finished_ms": 2761.3,
            "prefill_ms": 2.5,
            "output_token_count": 57,
            "finish_reason": "length"
          },
          {
            "id": 42,
            "arrival_ms": 0.0,
            "admitted_ms": 2055.92,
            "first_token_ms": 2058.71,
            "finished_ms": 3050.52,
            "prefill_ms": 2.79,
            "output_token_count": 69,
            "finish_reason": "length"
          },
          {
            "id": 43,
            "arrival_ms": 0.0,
            "admitted_ms": 2214.72,
            "first_token_ms": 2217.22,
            "finished_ms": 2790.47,
            "prefill_ms": 2.5,
            "output_token_count": 40,
            "finish_reason": "length"
          },
          {
            "id": 44,
            "arrival_ms": 0.0,
            "admitted_ms": 2243.05,
            "first_token_ms": 2255.68,
            "finished_ms": 2847.74,
            "prefill_ms": 12.64,
            "output_token_count": 42,
            "finish_reason": "length"
          },
          {
            "id": 45,
            "arrival_ms": 0.0,
            "admitted_ms": 2453.95,
            "first_token_ms": 2465.38,
            "finished_ms": 3102.46,
            "prefill_ms": 11.43,
            "output_token_count": 43,
            "finish_reason": "length"
          },
          {
            "id": 46,
            "arrival_ms": 0.0,
            "admitted_ms": 2545.47,
            "first_token_ms": 2553.21,
            "finished_ms": 3251.05,
            "prefill_ms": 7.74,
            "output_token_count": 47,
            "finish_reason": "length"
          },
          {
            "id": 47,
            "arrival_ms": 0.0,
            "admitted_ms": 2553.21,
            "first_token_ms": 2555.75,
            "finished_ms": 4828.62,
            "prefill_ms": 2.54,
            "output_token_count": 198,
            "finish_reason": "length"
          },
          {
            "id": 48,
            "arrival_ms": 0.0,
            "admitted_ms": 2761.38,
            "first_token_ms": 2776.85,
            "finished_ms": 4447.45,
            "prefill_ms": 15.47,
            "output_token_count": 124,
            "finish_reason": "length"
          },
          {
            "id": 49,
            "arrival_ms": 0.0,
            "admitted_ms": 2790.55,
            "first_token_ms": 2793.09,
            "finished_ms": 3188.41,
            "prefill_ms": 2.54,
            "output_token_count": 27,
            "finish_reason": "length"
          },
          {
            "id": 50,
            "arrival_ms": 0.0,
            "admitted_ms": 2847.82,
            "first_token_ms": 2850.31,
            "finished_ms": 3006.21,
            "prefill_ms": 2.49,
            "output_token_count": 11,
            "finish_reason": "length"
          },
          {
            "id": 51,
            "arrival_ms": 0.0,
            "admitted_ms": 2892.01,
            "first_token_ms": 2894.68,
            "finished_ms": 4015.62,
            "prefill_ms": 2.67,
            "output_token_count": 79,
            "finish_reason": "length"
          },
          {
            "id": 52,
            "arrival_ms": 0.0,
            "admitted_ms": 2894.68,
            "first_token_ms": 2897.14,
            "finished_ms": 4518.17,
            "prefill_ms": 2.46,
            "output_token_count": 124,
            "finish_reason": "length"
          },
          {
            "id": 53,
            "arrival_ms": 0.0,
            "admitted_ms": 2981.2,
            "first_token_ms": 2992.43,
            "finished_ms": 3788.13,
            "prefill_ms": 11.23,
            "output_token_count": 56,
            "finish_reason": "length"
          },
          {
            "id": 54,
            "arrival_ms": 0.0,
            "admitted_ms": 3006.29,
            "first_token_ms": 3008.93,
            "finished_ms": 3980.8,
            "prefill_ms": 2.64,
            "output_token_count": 69,
            "finish_reason": "length"
          },
          {
            "id": 55,
            "arrival_ms": 0.0,
            "admitted_ms": 3022.94,
            "first_token_ms": 3025.42,
            "finished_ms": 3400.83,
            "prefill_ms": 2.48,
            "output_token_count": 26,
            "finish_reason": "length"
          },
          {
            "id": 56,
            "arrival_ms": 0.0,
            "admitted_ms": 3050.6,
            "first_token_ms": 3061.08,
            "finished_ms": 4329.47,
            "prefill_ms": 10.48,
            "output_token_count": 96,
            "finish_reason": "length"
          },
          {
            "id": 57,
            "arrival_ms": 0.0,
            "admitted_ms": 3087.04,
            "first_token_ms": 3089.52,
            "finished_ms": 4957.81,
            "prefill_ms": 2.48,
            "output_token_count": 186,
            "finish_reason": "length"
          },
          {
            "id": 58,
            "arrival_ms": 0.0,
            "admitted_ms": 3102.53,
            "first_token_ms": 3105.18,
            "finished_ms": 4447.47,
            "prefill_ms": 2.65,
            "output_token_count": 103,
            "finish_reason": "length"
          },
          {
            "id": 59,
            "arrival_ms": 0.0,
            "admitted_ms": 3118.55,
            "first_token_ms": 3121.48,
            "finished_ms": 4715.68,
            "prefill_ms": 2.93,
            "output_token_count": 143,
            "finish_reason": "length"
          },
          {
            "id": 60,
            "arrival_ms": 0.0,
            "admitted_ms": 3188.48,
            "first_token_ms": 3198.34,
            "finished_ms": 3930.33,
            "prefill_ms": 9.86,
            "output_token_count": 53,
            "finish_reason": "length"
          },
          {
            "id": 61,
            "arrival_ms": 0.0,
            "admitted_ms": 3251.13,
            "first_token_ms": 3265.16,
            "finished_ms": 4500.86,
            "prefill_ms": 14.03,
            "output_token_count": 98,
            "finish_reason": "length"
          },
          {
            "id": 62,
            "arrival_ms": 0.0,
            "admitted_ms": 3400.91,
            "first_token_ms": 3403.66,
            "finished_ms": 4952.19,
            "prefill_ms": 2.75,
            "output_token_count": 164,
            "finish_reason": "length"
          },
          {
            "id": 63,
            "arrival_ms": 0.0,
            "admitted_ms": 3788.21,
            "first_token_ms": 3790.62,
            "finished_ms": 4803.57,
            "prefill_ms": 2.4,
            "output_token_count": 110,
            "finish_reason": "length"
          }
        ]
      },
      {
        "key": "fixed-optimized",
        "policy": "fixed",
        "engine": "optimized",
        "config": "fixed-optimized",
        "repeat": 2,
        "repeats": 3,
        "file": "ladder-fixed-optimized-r2.jsonl",
        "summary": {
          "device": "NVIDIA GH200 120GB",
          "scheduler": "fixed_batch",
          "batch_size": 16,
          "requests": 64,
          "output_tokens": 5571,
          "tokens_per_second": 4103.21,
          "elapsed_ms": 1357.72,
          "p50_total_ms": 759.01,
          "p95_total_ms": 1273.1,
          "p95_ttft_ms": 1083.44,
          "decode_steps": 872,
          "slot_occupancy": 0.3947,
          "mean_decode_batch": 6.315,
          "prefill": "batched",
          "prefill_calls": 19,
          "engine": {
            "attention": "fast",
            "cuda_graphs": true,
            "fused_norm": true,
            "gemm": "lt",
            "op_timing": false,
            "output": "gpu"
          }
        },
        "requests": [
          {
            "id": 0,
            "arrival_ms": 0.0,
            "admitted_ms": 0.95,
            "first_token_ms": 4.46,
            "finished_ms": 118.7,
            "prefill_ms": 3.5,
            "output_token_count": 68,
            "finish_reason": "length"
          },
          {
            "id": 1,
            "arrival_ms": 0.0,
            "admitted_ms": 0.95,
            "first_token_ms": 4.46,
            "finished_ms": 129.26,
            "prefill_ms": 3.5,
            "output_token_count": 75,
            "finish_reason": "length"
          },
          {
            "id": 2,
            "arrival_ms": 0.0,
            "admitted_ms": 4.46,
            "first_token_ms": 7.96,
            "finished_ms": 206.1,
            "prefill_ms": 3.49,
            "output_token_count": 126,
            "finish_reason": "length"
          },
          {
            "id": 3,
            "arrival_ms": 0.0,
            "admitted_ms": 4.46,
            "first_token_ms": 7.96,
            "finished_ms": 78.15,
            "prefill_ms": 3.49,
            "output_token_count": 41,
            "finish_reason": "length"
          },
          {
            "id": 4,
            "arrival_ms": 0.0,
            "admitted_ms": 7.96,
            "first_token_ms": 12.01,
            "finished_ms": 111.14,
            "prefill_ms": 4.05,
            "output_token_count": 63,
            "finish_reason": "length"
          },
          {
            "id": 5,
            "arrival_ms": 0.0,
            "admitted_ms": 7.96,
            "first_token_ms": 12.01,
            "finished_ms": 364.13,
            "prefill_ms": 4.05,
            "output_token_count": 231,
            "finish_reason": "length"
          },
          {
            "id": 6,
            "arrival_ms": 0.0,
            "admitted_ms": 12.02,
            "first_token_ms": 15.95,
            "finished_ms": 169.72,
            "prefill_ms": 3.93,
            "output_token_count": 102,
            "finish_reason": "length"
          },
          {
            "id": 7,
            "arrival_ms": 0.0,
            "admitted_ms": 12.02,
            "first_token_ms": 15.95,
            "finished_ms": 75.11,
            "prefill_ms": 3.93,
            "output_token_count": 39,
            "finish_reason": "length"
          },
          {
            "id": 8,
            "arrival_ms": 0.0,
            "admitted_ms": 12.02,
            "first_token_ms": 15.95,
            "finished_ms": 84.15,
            "prefill_ms": 3.93,
            "output_token_count": 45,
            "finish_reason": "length"
          },
          {
            "id": 9,
            "arrival_ms": 0.0,
            "admitted_ms": 12.02,
            "first_token_ms": 15.95,
            "finished_ms": 372.76,
            "prefill_ms": 3.93,
            "output_token_count": 237,
            "finish_reason": "length"
          },
          {
            "id": 10,
            "arrival_ms": 0.0,
            "admitted_ms": 12.02,
            "first_token_ms": 15.95,
            "finished_ms": 127.72,
            "prefill_ms": 3.93,
            "output_token_count": 74,
            "finish_reason": "length"
          },
          {
            "id": 11,
            "arrival_ms": 0.0,
            "admitted_ms": 12.02,
            "first_token_ms": 15.95,
            "finished_ms": 43.52,
            "prefill_ms": 3.93,
            "output_token_count": 18,
            "finish_reason": "length"
          },
          {
            "id": 12,
            "arrival_ms": 0.0,
            "admitted_ms": 12.02,
            "first_token_ms": 15.95,
            "finished_ms": 35.97,
            "prefill_ms": 3.93,
            "output_token_count": 13,
            "finish_reason": "length"
          },
          {
            "id": 13,
            "arrival_ms": 0.0,
            "admitted_ms": 15.95,
            "first_token_ms": 17.92,
            "finished_ms": 165.19,
            "prefill_ms": 1.97,
            "output_token_count": 99,
            "finish_reason": "length"
          },
          {
            "id": 14,
            "arrival_ms": 0.0,
            "admitted_ms": 15.95,
            "first_token_ms": 17.92,
            "finished_ms": 85.7,
            "prefill_ms": 1.97,
            "output_token_count": 46,
            "finish_reason": "length"
          },
          {
            "id": 15,
            "arrival_ms": 0.0,
            "admitted_ms": 15.95,
            "first_token_ms": 17.92,
            "finished_ms": 207.62,
            "prefill_ms": 1.97,
            "output_token_count": 127,
            "finish_reason": "length"
          },
          {
            "id": 16,
            "arrival_ms": 0.0,
            "admitted_ms": 372.79,
            "first_token_ms": 375.03,
            "finished_ms": 473.74,
            "prefill_ms": 2.24,
            "output_token_count": 59,
            "finish_reason": "length"
          },
          {
            "id": 17,
            "arrival_ms": 0.0,
            "admitted_ms": 372.79,
            "first_token_ms": 375.03,
            "finished_ms": 714.49,
            "prefill_ms": 2.24,
            "output_token_count": 218,
            "finish_reason": "length"
          },
          {
            "id": 18,
            "arrival_ms": 0.0,
            "admitted_ms": 372.79,
            "first_token_ms": 375.03,
            "finished_ms": 496.08,
            "prefill_ms": 2.24,
            "output_token_count": 74,
            "finish_reason": "length"
          },
          {
            "id": 19,
            "arrival_ms": 0.0,
            "admitted_ms": 372.79,
            "first_token_ms": 375.03,
            "finished_ms": 484.21,
            "prefill_ms": 2.24,
            "output_token_count": 66,
            "finish_reason": "length"
          },
          {
            "id": 20,
            "arrival_ms": 0.0,
            "admitted_ms": 375.03,
            "first_token_ms": 379.06,
            "finished_ms": 472.22,
            "prefill_ms": 4.03,
            "output_token_count": 58,
            "finish_reason": "length"
          },
          {
            "id": 21,
            "arrival_ms": 0.0,
            "admitted_ms": 375.03,
            "first_token_ms": 379.06,
            "finished_ms": 759.01,
            "prefill_ms": 4.03,
            "output_token_count": 249,
            "finish_reason": "length"
          },
          {
            "id": 22,
            "arrival_ms": 0.0,
            "admitted_ms": 375.03,
            "first_token_ms": 379.06,
            "finished_ms": 409.36,
            "prefill_ms": 4.03,
            "output_token_count": 16,
            "finish_reason": "length"
          },
          {
            "id": 23,
            "arrival_ms": 0.0,
            "admitted_ms": 375.03,
            "first_token_ms": 379.06,
            "finished_ms": 404.85,
            "prefill_ms": 4.03,
            "output_token_count": 13,
            "finish_reason": "length"
          },
          {
            "id": 24,
            "arrival_ms": 0.0,
            "admitted_ms": 379.06,
            "first_token_ms": 382.94,
            "finished_ms": 466.18,
            "prefill_ms": 3.87,
            "output_token_count": 54,
            "finish_reason": "length"
          },
          {
            "id": 25,
            "arrival_ms": 0.0,
            "admitted_ms": 379.06,
            "first_token_ms": 382.94,
            "finished_ms": 576.37,
            "prefill_ms": 3.87,
            "output_token_count": 127,
            "finish_reason": "length"
          },
          {
            "id": 26,
            "arrival_ms": 0.0,
            "admitted_ms": 379.06,
            "first_token_ms": 382.94,
            "finished_ms": 410.87,
            "prefill_ms": 3.87,
            "output_token_count": 17,
            "finish_reason": "length"
          },
          {
            "id": 27,
            "arrival_ms": 0.0,
            "admitted_ms": 379.06,
            "first_token_ms": 382.94,
            "finished_ms": 422.83,
            "prefill_ms": 3.87,
            "output_token_count": 25,
            "finish_reason": "length"
          },
          {
            "id": 28,
            "arrival_ms": 0.0,
            "admitted_ms": 379.06,
            "first_token_ms": 382.94,
            "finished_ms": 515.71,
            "prefill_ms": 3.87,
            "output_token_count": 87,
            "finish_reason": "length"
          },
          {
            "id": 29,
            "arrival_ms": 0.0,
            "admitted_ms": 382.94,
            "first_token_ms": 386.77,
            "finished_ms": 698.88,
            "prefill_ms": 3.83,
            "output_token_count": 207,
            "finish_reason": "length"
          },
          {
            "id": 30,
            "arrival_ms": 0.0,
            "admitted_ms": 382.94,
            "first_token_ms": 386.77,
            "finished_ms": 415.36,
            "prefill_ms": 3.83,
            "output_token_count": 20,
            "finish_reason": "length"
          },
          {
            "id": 31,
            "arrival_ms": 0.0,
            "admitted_ms": 382.94,
            "first_token_ms": 386.77,
            "finished_ms": 535.14,
            "prefill_ms": 3.83,
            "output_token_count": 100,
            "finish_reason": "length"
          },
          {
            "id": 32,
            "arrival_ms": 0.0,
            "admitted_ms": 759.03,
            "first_token_ms": 763.09,
            "finished_ms": 891.31,
            "prefill_ms": 4.06,
            "output_token_count": 78,
            "finish_reason": "length"
          },
          {
            "id": 33,
            "arrival_ms": 0.0,
            "admitted_ms": 759.03,
            "first_token_ms": 763.09,
            "finished_ms": 913.78,
            "prefill_ms": 4.06,
            "output_token_count": 93,
            "finish_reason": "length"
          },
          {
            "id": 34,
            "arrival_ms": 0.0,
            "admitted_ms": 759.03,
            "first_token_ms": 763.09,
            "finished_ms": 961.73,
            "prefill_ms": 4.06,
            "output_token_count": 125,
            "finish_reason": "length"
          },
          {
            "id": 35,
            "arrival_ms": 0.0,
            "admitted_ms": 759.03,
            "first_token_ms": 763.09,
            "finished_ms": 942.45,
            "prefill_ms": 4.06,
            "output_token_count": 112,
            "finish_reason": "length"
          },
          {
            "id": 36,
            "arrival_ms": 0.0,
            "admitted_ms": 759.03,
            "first_token_ms": 763.09,
            "finished_ms": 864.52,
            "prefill_ms": 4.06,
            "output_token_count": 60,
            "finish_reason": "length"
          },
          {
            "id": 37,
            "arrival_ms": 0.0,
            "admitted_ms": 763.09,
            "first_token_ms": 767.02,
            "finished_ms": 786.83,
            "prefill_ms": 3.93,
            "output_token_count": 8,
            "finish_reason": "length"
          },
          {
            "id": 38,
            "arrival_ms": 0.0,
            "admitted_ms": 763.09,
            "first_token_ms": 767.02,
            "finished_ms": 922.72,
            "prefill_ms": 3.93,
            "output_token_count": 99,
            "finish_reason": "length"
          },
          {
            "id": 39,
            "arrival_ms": 0.0,
            "admitted_ms": 763.09,
            "first_token_ms": 767.02,
            "finished_ms": 824.12,
            "prefill_ms": 3.93,
            "output_token_count": 33,
            "finish_reason": "length"
          },
          {
            "id": 40,
            "arrival_ms": 0.0,
            "admitted_ms": 767.02,
            "first_token_ms": 770.76,
            "finished_ms": 1069.68,
            "prefill_ms": 3.74,
            "output_token_count": 204,
            "finish_reason": "length"
          },
          {
            "id": 41,
            "arrival_ms": 0.0,
            "admitted_ms": 767.02,
            "first_token_ms": 770.76,
            "finished_ms": 859.99,
            "prefill_ms": 3.74,
            "output_token_count": 57,
            "finish_reason": "length"
          },
          {
            "id": 42,
            "arrival_ms": 0.0,
            "admitted_ms": 767.02,
            "first_token_ms": 770.76,
            "finished_ms": 877.95,
            "prefill_ms": 3.74,
            "output_token_count": 69,
            "finish_reason": "length"
          },
          {
            "id": 43,
            "arrival_ms": 0.0,
            "admitted_ms": 767.02,
            "first_token_ms": 770.76,
            "finished_ms": 834.64,
            "prefill_ms": 3.74,
            "output_token_count": 40,
            "finish_reason": "length"
          },
          {
            "id": 44,
            "arrival_ms": 0.0,
            "admitted_ms": 767.02,
            "first_token_ms": 770.76,
            "finished_ms": 837.63,
            "prefill_ms": 3.74,
            "output_token_count": 42,
            "finish_reason": "length"
          },
          {
            "id": 45,
            "arrival_ms": 0.0,
            "admitted_ms": 770.76,
            "first_token_ms": 773.86,
            "finished_ms": 839.12,
            "prefill_ms": 3.1,
            "output_token_count": 43,
            "finish_reason": "length"
          },
          {
            "id": 46,
            "arrival_ms": 0.0,
            "admitted_ms": 773.86,
            "first_token_ms": 776.31,
            "finished_ms": 845.1,
            "prefill_ms": 2.45,
            "output_token_count": 47,
            "finish_reason": "length"
          },
          {
            "id": 47,
            "arrival_ms": 0.0,
            "admitted_ms": 773.86,
            "first_token_ms": 776.31,
            "finished_ms": 1061.33,
            "prefill_ms": 2.45,
            "output_token_count": 198,
            "finish_reason": "length"
          },
          {
            "id": 48,
            "arrival_ms": 0.0,
            "admitted_ms": 1069.7,
            "first_token_ms": 1073.87,
            "finished_ms": 1273.09,
            "prefill_ms": 4.17,
            "output_token_count": 124,
            "finish_reason": "length"
          },
          {
            "id": 49,
            "arrival_ms": 0.0,
            "admitted_ms": 1069.7,
            "first_token_ms": 1073.87,
            "finished_ms": 1126.37,
            "prefill_ms": 4.17,
            "output_token_count": 27,
            "finish_reason": "length"
          },
          {
            "id": 50,
            "arrival_ms": 0.0,
            "admitted_ms": 1069.7,
            "first_token_ms": 1073.87,
            "finished_ms": 1102.35,
            "prefill_ms": 4.17,
            "output_token_count": 11,
            "finish_reason": "length"
          },
          {
            "id": 51,
            "arrival_ms": 0.0,
            "admitted_ms": 1069.7,
            "first_token_ms": 1073.87,
            "finished_ms": 1204.69,
            "prefill_ms": 4.17,
            "output_token_count": 79,
            "finish_reason": "length"
          },
          {
            "id": 52,
            "arrival_ms": 0.0,
            "admitted_ms": 1069.7,
            "first_token_ms": 1073.87,
            "finished_ms": 1273.1,
            "prefill_ms": 4.17,
            "output_token_count": 124,
            "finish_reason": "length"
          },
          {
            "id": 53,
            "arrival_ms": 0.0,
            "admitted_ms": 1073.87,
            "first_token_ms": 1077.27,
            "finished_ms": 1169.92,
            "prefill_ms": 3.4,
            "output_token_count": 56,
            "finish_reason": "length"
          },
          {
            "id": 54,
            "arrival_ms": 0.0,
            "admitted_ms": 1073.87,
            "first_token_ms": 1077.27,
            "finished_ms": 1189.48,
            "prefill_ms": 3.4,
            "output_token_count": 69,
            "finish_reason": "length"
          },
          {
            "id": 55,
            "arrival_ms": 0.0,
            "admitted_ms": 1073.87,
            "first_token_ms": 1077.27,
            "finished_ms": 1124.85,
            "prefill_ms": 3.4,
            "output_token_count": 26,
            "finish_reason": "length"
          },
          {
            "id": 56,
            "arrival_ms": 0.0,
            "admitted_ms": 1077.27,
            "first_token_ms": 1080.59,
            "finished_ms": 1230.69,
            "prefill_ms": 3.32,
            "output_token_count": 96,
            "finish_reason": "length"
          },
          {
            "id": 57,
            "arrival_ms": 0.0,
            "admitted_ms": 1077.27,
            "first_token_ms": 1080.59,
            "finished_ms": 1357.7,
            "prefill_ms": 3.32,
            "output_token_count": 186,
            "finish_reason": "length"
          },
          {
            "id": 58,
            "arrival_ms": 0.0,
            "admitted_ms": 1077.27,
            "first_token_ms": 1080.59,
            "finished_ms": 1241.29,
            "prefill_ms": 3.32,
            "output_token_count": 103,
            "finish_reason": "length"
          },
          {
            "id": 59,
            "arrival_ms": 0.0,
            "admitted_ms": 1077.27,
            "first_token_ms": 1080.59,
            "finished_ms": 1298.87,
            "prefill_ms": 3.32,
            "output_token_count": 143,
            "finish_reason": "length"
          },
          {
            "id": 60,
            "arrival_ms": 0.0,
            "admitted_ms": 1080.59,
            "first_token_ms": 1083.44,
            "finished_ms": 1165.39,
            "prefill_ms": 2.84,
            "output_token_count": 53,
            "finish_reason": "length"
          },
          {
            "id": 61,
            "arrival_ms": 0.0,
            "admitted_ms": 1083.44,
            "first_token_ms": 1087.24,
            "finished_ms": 1233.73,
            "prefill_ms": 3.8,
            "output_token_count": 98,
            "finish_reason": "length"
          },
          {
            "id": 62,
            "arrival_ms": 0.0,
            "admitted_ms": 1083.44,
            "first_token_ms": 1087.24,
            "finished_ms": 1327.44,
            "prefill_ms": 3.8,
            "output_token_count": 164,
            "finish_reason": "length"
          },
          {
            "id": 63,
            "arrival_ms": 0.0,
            "admitted_ms": 1083.44,
            "first_token_ms": 1087.24,
            "finished_ms": 1251.91,
            "prefill_ms": 3.8,
            "output_token_count": 110,
            "finish_reason": "length"
          }
        ]
      },
      {
        "key": "continuous-optimized",
        "policy": "continuous",
        "engine": "optimized",
        "config": "preset-optimized",
        "repeat": 1,
        "repeats": 3,
        "file": "ladder-preset-optimized-r1.jsonl",
        "summary": {
          "device": "NVIDIA GH200 120GB",
          "scheduler": "continuous_batch",
          "batch_size": 16,
          "requests": 64,
          "output_tokens": 5571,
          "tokens_per_second": 7404.06,
          "elapsed_ms": 752.43,
          "p50_total_ms": 385.89,
          "p95_total_ms": 715.49,
          "p95_ttft_ms": 481.08,
          "decode_steps": 420,
          "slot_occupancy": 0.8195,
          "mean_decode_batch": 13.112,
          "prefill": "batched",
          "prefill_calls": 50,
          "engine": {
            "attention": "fast",
            "cuda_graphs": true,
            "fused_norm": true,
            "gemm": "lt",
            "op_timing": false,
            "output": "gpu"
          }
        },
        "requests": [
          {
            "id": 0,
            "arrival_ms": 0.0,
            "admitted_ms": 1.01,
            "first_token_ms": 4.47,
            "finished_ms": 134.85,
            "prefill_ms": 3.46,
            "output_token_count": 68,
            "finish_reason": "length"
          },
          {
            "id": 1,
            "arrival_ms": 0.0,
            "admitted_ms": 1.01,
            "first_token_ms": 4.47,
            "finished_ms": 148.98,
            "prefill_ms": 3.46,
            "output_token_count": 75,
            "finish_reason": "length"
          },
          {
            "id": 2,
            "arrival_ms": 0.0,
            "admitted_ms": 4.48,
            "first_token_ms": 7.96,
            "finished_ms": 252.16,
            "prefill_ms": 3.49,
            "output_token_count": 126,
            "finish_reason": "length"
          },
          {
            "id": 3,
            "arrival_ms": 0.0,
            "admitted_ms": 4.48,
            "first_token_ms": 7.96,
            "finished_ms": 84.96,
            "prefill_ms": 3.49,
            "output_token_count": 41,
            "finish_reason": "length"
          },
          {
            "id": 4,
            "arrival_ms": 0.0,
            "admitted_ms": 7.97,
            "first_token_ms": 10.27,
            "finished_ms": 125.49,
            "prefill_ms": 2.31,
            "output_token_count": 63,
            "finish_reason": "length"
          },
          {
            "id": 5,
            "arrival_ms": 0.0,
            "admitted_ms": 11.8,
            "first_token_ms": 14.94,
            "finished_ms": 451.41,
            "prefill_ms": 3.13,
            "output_token_count": 231,
            "finish_reason": "length"
          },
          {
            "id": 6,
            "arrival_ms": 0.0,
            "admitted_ms": 14.94,
            "first_token_ms": 18.86,
            "finished_ms": 205.64,
            "prefill_ms": 3.92,
            "output_token_count": 102,
            "finish_reason": "length"
          },
          {
            "id": 7,
            "arrival_ms": 0.0,
            "admitted_ms": 14.94,
            "first_token_ms": 18.86,
            "finished_ms": 81.71,
            "prefill_ms": 3.92,
            "output_token_count": 39,
            "finish_reason": "length"
          },
          {
            "id": 8,
            "arrival_ms": 0.0,
            "admitted_ms": 14.94,
            "first_token_ms": 18.86,
            "finished_ms": 94.27,
            "prefill_ms": 3.92,
            "output_token_count": 45,
            "finish_reason": "length"
          },
          {
            "id": 9,
            "arrival_ms": 0.0,
            "admitted_ms": 14.94,
            "first_token_ms": 18.86,
            "finished_ms": 468.64,
            "prefill_ms": 3.92,
            "output_token_count": 237,
            "finish_reason": "length"
          },
          {
            "id": 10,
            "arrival_ms": 0.0,
            "admitted_ms": 14.94,
            "first_token_ms": 18.86,
            "finished_ms": 149.0,
            "prefill_ms": 3.92,
            "output_token_count": 74,
            "finish_reason": "length"
          },
          {
            "id": 11,
            "arrival_ms": 0.0,
            "admitted_ms": 14.94,
            "first_token_ms": 18.86,
            "finished_ms": 48.32,
            "prefill_ms": 3.92,
            "output_token_count": 18,
            "finish_reason": "length"
          },
          {
            "id": 12,
            "arrival_ms": 0.0,
            "admitted_ms": 14.94,
            "first_token_ms": 18.86,
            "finished_ms": 38.98,
            "prefill_ms": 3.92,
            "output_token_count": 13,
            "finish_reason": "length"
          },
          {
            "id": 13,
            "arrival_ms": 0.0,
            "admitted_ms": 18.87,
            "first_token_ms": 20.83,
            "finished_ms": 197.65,
            "prefill_ms": 1.96,
            "output_token_count": 99,
            "finish_reason": "length"
          },
          {
            "id": 14,
            "arrival_ms": 0.0,
            "admitted_ms": 18.87,
            "first_token_ms": 20.83,
            "finished_ms": 99.4,
            "prefill_ms": 1.96,
            "output_token_count": 46,
            "finish_reason": "length"
          },
          {
            "id": 15,
            "arrival_ms": 0.0,
            "admitted_ms": 18.87,
            "first_token_ms": 20.83,
            "finished_ms": 258.16,
            "prefill_ms": 1.96,
            "output_token_count": 127,
            "finish_reason": "length"
          },
          {
            "id": 16,
            "arrival_ms": 0.0,
            "admitted_ms": 39.03,
            "first_token_ms": 40.79,
            "finished_ms": 142.67,
            "prefill_ms": 1.76,
            "output_token_count": 59,
            "finish_reason": "length"
          },
          {
            "id": 17,
            "arrival_ms": 0.0,
            "admitted_ms": 48.34,
            "first_token_ms": 50.0,
            "finished_ms": 462.22,
            "prefill_ms": 1.66,
            "output_token_count": 218,
            "finish_reason": "length"
          },
          {
            "id": 18,
            "arrival_ms": 0.0,
            "admitted_ms": 81.73,
            "first_token_ms": 83.45,
            "finished_ms": 226.41,
            "prefill_ms": 1.72,
            "output_token_count": 74,
            "finish_reason": "length"
          },
          {
            "id": 19,
            "arrival_ms": 0.0,
            "admitted_ms": 84.98,
            "first_token_ms": 86.7,
            "finished_ms": 212.13,
            "prefill_ms": 1.72,
            "output_token_count": 66,
            "finish_reason": "length"
          },
          {
            "id": 20,
            "arrival_ms": 0.0,
            "admitted_ms": 94.29,
            "first_token_ms": 97.88,
            "finished_ms": 205.65,
            "prefill_ms": 3.58,
            "output_token_count": 58,
            "finish_reason": "length"
          },
          {
            "id": 21,
            "arrival_ms": 0.0,
            "admitted_ms": 99.42,
            "first_token_ms": 101.12,
            "finished_ms": 571.42,
            "prefill_ms": 1.7,
            "output_token_count": 249,
            "finish_reason": "length"
          },
          {
            "id": 22,
            "arrival_ms": 0.0,
            "admitted_ms": 125.51,
            "first_token_ms": 127.21,
            "finished_ms": 156.98,
            "prefill_ms": 1.71,
            "output_token_count": 16,
            "finish_reason": "length"
          },
          {
            "id": 23,
            "arrival_ms": 0.0,
            "admitted_ms": 134.87,
            "first_token_ms": 136.54,
            "finished_ms": 161.69,
            "prefill_ms": 1.66,
            "output_token_count": 13,
            "finish_reason": "length"
          },
          {
            "id": 24,
            "arrival_ms": 0.0,
            "admitted_ms": 142.69,
            "first_token_ms": 144.39,
            "finished_ms": 248.25,
            "prefill_ms": 1.7,
            "output_token_count": 54,
            "finish_reason": "length"
          },
          {
            "id": 25,
            "arrival_ms": 0.0,
            "admitted_ms": 149.02,
            "first_token_ms": 152.39,
            "finished_ms": 385.87,
            "prefill_ms": 3.38,
            "output_token_count": 127,
            "finish_reason": "length"
          },
          {
            "id": 26,
            "arrival_ms": 0.0,
            "admitted_ms": 149.02,
            "first_token_ms": 152.39,
            "finished_ms": 180.25,
            "prefill_ms": 3.38,
            "output_token_count": 17,
            "finish_reason": "length"
          },
          {
            "id": 27,
            "arrival_ms": 0.0,
            "admitted_ms": 157.0,
            "first_token_ms": 158.63,
            "finished_ms": 202.41,
            "prefill_ms": 1.63,
            "output_token_count": 25,
            "finish_reason": "length"
          },
          {
            "id": 28,
            "arrival_ms": 0.0,
            "admitted_ms": 161.71,
            "first_token_ms": 163.41,
            "finished_ms": 321.75,
            "prefill_ms": 1.7,
            "output_token_count": 87,
            "finish_reason": "length"
          },
          {
            "id": 29,
            "arrival_ms": 0.0,
            "admitted_ms": 180.27,
            "first_token_ms": 183.89,
            "finished_ms": 574.7,
            "prefill_ms": 3.62,
            "output_token_count": 207,
            "finish_reason": "length"
          },
          {
            "id": 30,
            "arrival_ms": 0.0,
            "admitted_ms": 197.67,
            "first_token_ms": 199.34,
            "finished_ms": 237.38,
            "prefill_ms": 1.67,
            "output_token_count": 20,
            "finish_reason": "length"
          },
          {
            "id": 31,
            "arrival_ms": 0.0,
            "admitted_ms": 202.43,
            "first_token_ms": 204.1,
            "finished_ms": 385.89,
            "prefill_ms": 1.67,
            "output_token_count": 100,
            "finish_reason": "length"
          },
          {
            "id": 32,
            "arrival_ms": 0.0,
            "admitted_ms": 205.67,
            "first_token_ms": 207.52,
            "finished_ms": 346.67,
            "prefill_ms": 1.85,
            "output_token_count": 78,
            "finish_reason": "length"
          },
          {
            "id": 33,
            "arrival_ms": 0.0,
            "admitted_ms": 205.67,
            "first_token_ms": 207.52,
            "finished_ms": 373.4,
            "prefill_ms": 1.85,
            "output_token_count": 93,
            "finish_reason": "length"
          },
          {
            "id": 34,
            "arrival_ms": 0.0,
            "admitted_ms": 212.15,
            "first_token_ms": 215.64,
            "finished_ms": 443.44,
            "prefill_ms": 3.49,
            "output_token_count": 125,
            "finish_reason": "length"
          },
          {
            "id": 35,
            "arrival_ms": 0.0,
            "admitted_ms": 226.43,
            "first_token_ms": 228.14,
            "finished_ms": 432.09,
            "prefill_ms": 1.7,
            "output_token_count": 112,
            "finish_reason": "length"
          },
          {
            "id": 36,
            "arrival_ms": 0.0,
            "admitted_ms": 237.4,
            "first_token_ms": 239.05,
            "finished_ms": 341.99,
            "prefill_ms": 1.65,
            "output_token_count": 60,
            "finish_reason": "length"
          },
          {
            "id": 37,
            "arrival_ms": 0.0,
            "admitted_ms": 248.27,
            "first_token_ms": 250.63,
            "finished_ms": 266.07,
            "prefill_ms": 2.36,
            "output_token_count": 8,
            "finish_reason": "length"
          },
          {
            "id": 38,
            "arrival_ms": 0.0,
            "admitted_ms": 252.19,
            "first_token_ms": 255.08,
            "finished_ms": 432.1,
            "prefill_ms": 2.89,
            "output_token_count": 99,
            "finish_reason": "length"
          },
          {
            "id": 39,
            "arrival_ms": 0.0,
            "admitted_ms": 258.19,
            "first_token_ms": 259.93,
            "finished_ms": 310.79,
            "prefill_ms": 1.74,
            "output_token_count": 33,
            "finish_reason": "length"
          },
          {
            "id": 40,
            "arrival_ms": 0.0,
            "admitted_ms": 266.09,
            "first_token_ms": 267.7,
            "finished_ms": 632.61,
            "prefill_ms": 1.61,
            "output_token_count": 204,
            "finish_reason": "length"
          },
          {
            "id": 41,
            "arrival_ms": 0.0,
            "admitted_ms": 310.81,
            "first_token_ms": 312.46,
            "finished_ms": 412.23,
            "prefill_ms": 1.66,
            "output_token_count": 57,
            "finish_reason": "length"
          },
          {
            "id": 42,
            "arrival_ms": 0.0,
            "admitted_ms": 321.77,
            "first_token_ms": 323.39,
            "finished_ms": 456.21,
            "prefill_ms": 1.62,
            "output_token_count": 69,
            "finish_reason": "length"
          },
          {
            "id": 43,
            "arrival_ms": 0.0,
            "admitted_ms": 342.01,
            "first_token_ms": 343.59,
            "finished_ms": 417.59,
            "prefill_ms": 1.58,
            "output_token_count": 40,
            "finish_reason": "length"
          },
          {
            "id": 44,
            "arrival_ms": 0.0,
            "admitted_ms": 346.69,
            "first_token_ms": 350.08,
            "finished_ms": 425.66,
            "prefill_ms": 3.4,
            "output_token_count": 42,
            "finish_reason": "length"
          },
          {
            "id": 45,
            "arrival_ms": 0.0,
            "admitted_ms": 373.42,
            "first_token_ms": 376.49,
            "finished_ms": 465.4,
            "prefill_ms": 3.07,
            "output_token_count": 43,
            "finish_reason": "length"
          },
          {
            "id": 46,
            "arrival_ms": 0.0,
            "admitted_ms": 385.9,
            "first_token_ms": 388.37,
            "finished_ms": 487.44,
            "prefill_ms": 2.47,
            "output_token_count": 47,
            "finish_reason": "length"
          },
          {
            "id": 47,
            "arrival_ms": 0.0,
            "admitted_ms": 385.9,
            "first_token_ms": 388.37,
            "finished_ms": 721.03,
            "prefill_ms": 2.47,
            "output_token_count": 198,
            "finish_reason": "length"
          },
          {
            "id": 48,
            "arrival_ms": 0.0,
            "admitted_ms": 412.25,
            "first_token_ms": 415.97,
            "finished_ms": 638.76,
            "prefill_ms": 3.72,
            "output_token_count": 124,
            "finish_reason": "length"
          },
          {
            "id": 49,
            "arrival_ms": 0.0,
            "admitted_ms": 417.61,
            "first_token_ms": 419.27,
            "finished_ms": 478.21,
            "prefill_ms": 1.67,
            "output_token_count": 27,
            "finish_reason": "length"
          },
          {
            "id": 50,
            "arrival_ms": 0.0,
            "admitted_ms": 425.68,
            "first_token_ms": 427.27,
            "finished_ms": 448.12,
            "prefill_ms": 1.59,
            "output_token_count": 11,
            "finish_reason": "length"
          },
          {
            "id": 51,
            "arrival_ms": 0.0,
            "admitted_ms": 432.11,
            "first_token_ms": 433.82,
            "finished_ms": 582.39,
            "prefill_ms": 1.71,
            "output_token_count": 79,
            "finish_reason": "length"
          },
          {
            "id": 52,
            "arrival_ms": 0.0,
            "admitted_ms": 432.11,
            "first_token_ms": 433.82,
            "finished_ms": 650.51,
            "prefill_ms": 1.71,
            "output_token_count": 124,
            "finish_reason": "length"
          },
          {
            "id": 53,
            "arrival_ms": 0.0,
            "admitted_ms": 443.46,
            "first_token_ms": 446.5,
            "finished_ms": 553.7,
            "prefill_ms": 3.05,
            "output_token_count": 56,
            "finish_reason": "length"
          },
          {
            "id": 54,
            "arrival_ms": 0.0,
            "admitted_ms": 448.13,
            "first_token_ms": 449.78,
            "finished_ms": 577.8,
            "prefill_ms": 1.65,
            "output_token_count": 69,
            "finish_reason": "length"
          },
          {
            "id": 55,
            "arrival_ms": 0.0,
            "admitted_ms": 451.43,
            "first_token_ms": 453.09,
            "finished_ms": 507.06,
            "prefill_ms": 1.66,
            "output_token_count": 26,
            "finish_reason": "length"
          },
          {
            "id": 56,
            "arrival_ms": 0.0,
            "admitted_ms": 456.23,
            "first_token_ms": 459.1,
            "finished_ms": 623.34,
            "prefill_ms": 2.88,
            "output_token_count": 96,
            "finish_reason": "length"
          },
          {
            "id": 57,
            "arrival_ms": 0.0,
            "admitted_ms": 462.24,
            "first_token_ms": 463.83,
            "finished_ms": 752.41,
            "prefill_ms": 1.6,
            "output_token_count": 186,
            "finish_reason": "length"
          },
          {
            "id": 58,
            "arrival_ms": 0.0,
            "admitted_ms": 465.41,
            "first_token_ms": 467.07,
            "finished_ms": 638.77,
            "prefill_ms": 1.66,
            "output_token_count": 103,
            "finish_reason": "length"
          },
          {
            "id": 59,
            "arrival_ms": 0.0,
            "admitted_ms": 468.67,
            "first_token_ms": 470.37,
            "finished_ms": 696.0,
            "prefill_ms": 1.7,
            "output_token_count": 143,
            "finish_reason": "length"
          },
          {
            "id": 60,
            "arrival_ms": 0.0,
            "admitted_ms": 478.23,
            "first_token_ms": 481.08,
            "finished_ms": 571.44,
            "prefill_ms": 2.86,
            "output_token_count": 53,
            "finish_reason": "length"
          },
          {
            "id": 61,
            "arrival_ms": 0.0,
            "admitted_ms": 487.46,
            "first_token_ms": 491.05,
            "finished_ms": 646.32,
            "prefill_ms": 3.59,
            "output_token_count": 98,
            "finish_reason": "length"
          },
          {
            "id": 62,
            "arrival_ms": 0.0,
            "admitted_ms": 507.07,
            "first_token_ms": 508.68,
            "finished_ms": 750.98,
            "prefill_ms": 1.6,
            "output_token_count": 164,
            "finish_reason": "length"
          },
          {
            "id": 63,
            "arrival_ms": 0.0,
            "admitted_ms": 553.71,
            "first_token_ms": 555.25,
            "finished_ms": 715.49,
            "prefill_ms": 1.53,
            "output_token_count": 110,
            "finish_reason": "length"
          }
        ]
      }
    ],
    "ladders": [
      {
        "key": "gh200",
        "label": "GH200",
        "device": "NVIDIA GH200 120GB",
        "source_path": "results/vista-1177672/bench/summary.json",
        "source_url": null,
        "slurm_job": "1177672",
        "commit": "a86e411d319e0832fbec6486e9278043288fc1f1",
        "tree_clean": true,
        "date_utc": "Sat Nov 28 08:43:56 PM UTC 2026",
        "repeats": 3,
        "workload": {
          "requests": 64,
          "prompt_tokens": 7229,
          "output_tokens": 5571
        },
        "rows": [
          {
            "config": "serial-naive",
            "change": "one request at a time, original engine",
            "policy": "fixed",
            "slots": 1,
            "tokens_per_second": 188.59,
            "p95_latency_s": 27.6254,
            "p95_ttft_s": 27.2631,
            "decode_gpu_ms_per_step": 5.165,
            "slot_occupancy": 1.0,
            "speedup_vs_serial_naive": 1.0,
            "decode_steps": 5507,
            "runs": 3
          },
          {
            "config": "fixed-naive",
            "change": "fixed batching, 16 slots",
            "policy": "fixed",
            "slots": 16,
            "tokens_per_second": 639.38,
            "p95_latency_s": 8.3697,
            "p95_ttft_s": 6.998,
            "decode_gpu_ms_per_step": 8.794,
            "slot_occupancy": 0.3947,
            "speedup_vs_serial_naive": 3.39,
            "decode_steps": 872,
            "runs": 3
          },
          {
            "config": "continuous-naive",
            "change": "continuous batching",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 1123.68,
            "p95_latency_s": 4.8036,
            "p95_ttft_s": 3.1983,
            "decode_gpu_ms_per_step": 9.197,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 5.958,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "+gpu-select",
            "change": "greedy token chosen on the GPU",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 1318.92,
            "p95_latency_s": 4.0755,
            "p95_ttft_s": 2.6667,
            "decode_gpu_ms_per_step": 9.257,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 6.994,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "+fast-attention",
            "change": "grouped-query attention kernel",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 4854.6,
            "p95_latency_s": 1.0898,
            "p95_ttft_s": 0.7323,
            "decode_gpu_ms_per_step": 2.303,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 25.741,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "+fused-norm",
            "change": "fused residual+norm, RoPE, activation",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 5418.53,
            "p95_latency_s": 0.9787,
            "p95_ttft_s": 0.657,
            "decode_gpu_ms_per_step": 2.063,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 28.732,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "+fused-gemm",
            "change": "QKV and gate/up projections merged",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 6214.79,
            "p95_latency_s": 0.8526,
            "p95_ttft_s": 0.575,
            "decode_gpu_ms_per_step": 1.801,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 32.954,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "+cublaslt",
            "change": "cuBLASLt with tuned algorithms",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 6439.79,
            "p95_latency_s": 0.8227,
            "p95_ttft_s": 0.5553,
            "decode_gpu_ms_per_step": 1.715,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 34.147,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "+batched-prefill",
            "change": "admitted prompts prefilled together",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 6607.52,
            "p95_latency_s": 0.8003,
            "p95_ttft_s": 0.534,
            "decode_gpu_ms_per_step": 1.721,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 35.036,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "+cuda-graphs",
            "change": "decode steps replayed from CUDA graphs",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 7415.2,
            "p95_latency_s": 0.7146,
            "p95_ttft_s": 0.48,
            "decode_gpu_ms_per_step": 1.503,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 39.319,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "custom-gemm",
            "change": "top row with the weight-streaming decode GEMM",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 3660.02,
            "p95_latency_s": 1.4862,
            "p95_ttft_s": 1.0469,
            "decode_gpu_ms_per_step": 3.335,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 19.407,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "custom-fused-output",
            "change": "custom GEMM plus logits and argmax in one kernel",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 3355.81,
            "p95_latency_s": 1.6162,
            "p95_ttft_s": 1.1313,
            "decode_gpu_ms_per_step": 3.627,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 17.794,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "preset-optimized",
            "change": "--preset optimized, kernels chosen for this GPU",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 7404.06,
            "p95_latency_s": 0.7155,
            "p95_ttft_s": 0.4811,
            "decode_gpu_ms_per_step": 1.505,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 39.26,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "fixed-optimized",
            "change": "fixed batching with --preset optimized",
            "policy": "fixed",
            "slots": 16,
            "tokens_per_second": 4103.21,
            "p95_latency_s": 1.2731,
            "p95_ttft_s": 1.0834,
            "decode_gpu_ms_per_step": 1.469,
            "slot_occupancy": 0.3947,
            "speedup_vs_serial_naive": 21.757,
            "decode_steps": 872,
            "runs": 3
          },
          {
            "config": "serial-optimized",
            "change": "one request at a time with --preset optimized",
            "policy": "fixed",
            "slots": 1,
            "tokens_per_second": 717.92,
            "p95_latency_s": 7.243,
            "p95_ttft_s": 7.1683,
            "decode_gpu_ms_per_step": 1.374,
            "slot_occupancy": 1.0,
            "speedup_vs_serial_naive": 3.807,
            "decode_steps": 5507,
            "runs": 3
          }
        ]
      },
      {
        "key": "turing",
        "label": "GTX 1650 Ti",
        "device": "NVIDIA GeForce GTX 1650 Ti",
        "source_path": "docs/validation-results/msi-gtx1650ti-20261128b/suite/bench/summary.json",
        "source_url": "https://github.com/AndrewYin04/llm-inference-engine/tree/a86e411d319e0832fbec6486e9278043288fc1f1/docs/validation-results/msi-gtx1650ti-20261128b/suite/bench",
        "slurm_job": null,
        "commit": "efdbb4f215c171d8eda955aba6accb041fc9a31f",
        "tree_clean": false,
        "date_utc": "Sat Nov 28 04:13:11 PM UTC 2026",
        "repeats": 3,
        "workload": {
          "requests": 64,
          "prompt_tokens": 7229,
          "output_tokens": 5571
        },
        "rows": [
          {
            "config": "serial-naive",
            "change": "one request at a time, original engine",
            "policy": "fixed",
            "slots": 1,
            "tokens_per_second": 50.18,
            "p95_latency_s": 103.7477,
            "p95_ttft_s": 102.7224,
            "decode_gpu_ms_per_step": 17.683,
            "slot_occupancy": 1.0,
            "speedup_vs_serial_naive": 1.0,
            "decode_steps": 5507,
            "runs": 3
          },
          {
            "config": "fixed-naive",
            "change": "fixed batching, 16 slots",
            "policy": "fixed",
            "slots": 16,
            "tokens_per_second": 62.7,
            "p95_latency_s": 84.9975,
            "p95_ttft_s": 72.2883,
            "decode_gpu_ms_per_step": 85.854,
            "slot_occupancy": 0.3947,
            "speedup_vs_serial_naive": 1.249,
            "decode_steps": 872,
            "runs": 3
          },
          {
            "config": "continuous-naive",
            "change": "continuous batching",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 102.57,
            "p95_latency_s": 52.1297,
            "p95_ttft_s": 36.543,
            "decode_gpu_ms_per_step": 95.377,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 2.044,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "+gpu-select",
            "change": "greedy token chosen on the GPU",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 106.56,
            "p95_latency_s": 50.1113,
            "p95_ttft_s": 35.0466,
            "decode_gpu_ms_per_step": 96.29,
            "slot_occupancy": 0.8214,
            "speedup_vs_serial_naive": 2.123,
            "decode_steps": 419,
            "runs": 3
          },
          {
            "config": "+fast-attention",
            "change": "grouped-query attention kernel",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 121.5,
            "p95_latency_s": 43.745,
            "p95_ttft_s": 30.3667,
            "decode_gpu_ms_per_step": 85.022,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 2.421,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "+fused-norm",
            "change": "fused residual+norm, RoPE, activation",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 121.66,
            "p95_latency_s": 43.7065,
            "p95_ttft_s": 30.2785,
            "decode_gpu_ms_per_step": 84.828,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 2.424,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "+fused-gemm",
            "change": "QKV and gate/up projections merged",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 125.67,
            "p95_latency_s": 42.3244,
            "p95_ttft_s": 29.371,
            "decode_gpu_ms_per_step": 81.773,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 2.504,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "+cublaslt",
            "change": "cuBLASLt with tuned algorithms",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 125.64,
            "p95_latency_s": 42.3201,
            "p95_ttft_s": 29.37,
            "decode_gpu_ms_per_step": 81.824,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 2.504,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "+batched-prefill",
            "change": "admitted prompts prefilled together",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 126.34,
            "p95_latency_s": 42.0744,
            "p95_ttft_s": 29.1166,
            "decode_gpu_ms_per_step": 81.827,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 2.518,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "+cuda-graphs",
            "change": "decode steps replayed from CUDA graphs",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 126.31,
            "p95_latency_s": 42.0838,
            "p95_ttft_s": 29.0993,
            "decode_gpu_ms_per_step": 82.056,
            "slot_occupancy": 0.8214,
            "speedup_vs_serial_naive": 2.517,
            "decode_steps": 419,
            "runs": 3
          },
          {
            "config": "custom-gemm",
            "change": "top row with the weight-streaming decode GEMM",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 253.4,
            "p95_latency_s": 21.6238,
            "p95_ttft_s": 17.4148,
            "decode_gpu_ms_per_step": 29.195,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 5.05,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "custom-fused-output",
            "change": "custom GEMM plus logits and argmax in one kernel",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 248.86,
            "p95_latency_s": 22.0261,
            "p95_ttft_s": 17.7149,
            "decode_gpu_ms_per_step": 30.293,
            "slot_occupancy": 0.8214,
            "speedup_vs_serial_naive": 4.959,
            "decode_steps": 419,
            "runs": 3
          },
          {
            "config": "preset-optimized",
            "change": "--preset optimized, kernels chosen for this GPU",
            "policy": "continuous",
            "slots": 16,
            "tokens_per_second": 253.52,
            "p95_latency_s": 21.6136,
            "p95_ttft_s": 17.412,
            "decode_gpu_ms_per_step": 29.176,
            "slot_occupancy": 0.8195,
            "speedup_vs_serial_naive": 5.052,
            "decode_steps": 420,
            "runs": 3
          },
          {
            "config": "fixed-optimized",
            "change": "fixed batching with --preset optimized",
            "policy": "fixed",
            "slots": 16,
            "tokens_per_second": 224.45,
            "p95_latency_s": 23.9613,
            "p95_ttft_s": 20.4849,
            "decode_gpu_ms_per_step": 18.702,
            "slot_occupancy": 0.3947,
            "speedup_vs_serial_naive": 4.473,
            "decode_steps": 872,
            "runs": 3
          },
          {
            "config": "serial-optimized",
            "change": "one request at a time with --preset optimized",
            "policy": "fixed",
            "slots": 1,
            "tokens_per_second": 65.13,
            "p95_latency_s": 79.955,
            "p95_ttft_s": 79.2385,
            "decode_gpu_ms_per_step": 13.719,
            "slot_occupancy": 1.0,
            "speedup_vs_serial_naive": 1.298,
            "decode_steps": 5507,
            "runs": 3
          }
        ]
      }
    ],
    "load": [
      {
        "load": 0.25,
        "arrivals_per_s": 21.26,
        "policy": "fixed",
        "tokens_per_second": 1534.57,
        "p50_latency_s": 0.2285,
        "p95_latency_s": 0.4632,
        "p95_ttft_s": 0.2673,
        "output_tokens": 5206,
        "runs": 1
      },
      {
        "load": 0.25,
        "arrivals_per_s": 21.26,
        "policy": "continuous",
        "tokens_per_second": 1562.5,
        "p50_latency_s": 0.1006,
        "p95_latency_s": 0.3066,
        "p95_ttft_s": 0.0043,
        "output_tokens": 5206,
        "runs": 1
      },
      {
        "load": 0.5,
        "arrivals_per_s": 42.53,
        "policy": "fixed",
        "tokens_per_second": 2689.49,
        "p50_latency_s": 0.302,
        "p95_latency_s": 0.4776,
        "p95_ttft_s": 0.3279,
        "output_tokens": 5206,
        "runs": 1
      },
      {
        "load": 0.5,
        "arrivals_per_s": 42.53,
        "policy": "continuous",
        "tokens_per_second": 2966.89,
        "p50_latency_s": 0.104,
        "p95_latency_s": 0.3297,
        "p95_ttft_s": 0.005,
        "output_tokens": 5206,
        "runs": 1
      },
      {
        "load": 0.75,
        "arrivals_per_s": 63.79,
        "policy": "fixed",
        "tokens_per_second": 3362.08,
        "p50_latency_s": 0.3667,
        "p95_latency_s": 0.5835,
        "p95_ttft_s": 0.4955,
        "output_tokens": 5206,
        "runs": 1
      },
      {
        "load": 0.75,
        "arrivals_per_s": 63.79,
        "policy": "continuous",
        "tokens_per_second": 4194.07,
        "p50_latency_s": 0.1069,
        "p95_latency_s": 0.35,
        "p95_ttft_s": 0.0056,
        "output_tokens": 5206,
        "runs": 1
      },
      {
        "load": 1.0,
        "arrivals_per_s": 85.06,
        "policy": "fixed",
        "tokens_per_second": 3371.07,
        "p50_latency_s": 0.4721,
        "p95_latency_s": 0.7812,
        "p95_ttft_s": 0.6973,
        "output_tokens": 5206,
        "runs": 1
      },
      {
        "load": 1.0,
        "arrivals_per_s": 85.06,
        "policy": "continuous",
        "tokens_per_second": 5198.3,
        "p50_latency_s": 0.1191,
        "p95_latency_s": 0.3769,
        "p95_ttft_s": 0.0106,
        "output_tokens": 5206,
        "runs": 1
      },
      {
        "load": 1.5,
        "arrivals_per_s": 127.59,
        "policy": "fixed",
        "tokens_per_second": 3361.58,
        "p50_latency_s": 0.5626,
        "p95_latency_s": 1.0073,
        "p95_ttft_s": 0.9184,
        "output_tokens": 5206,
        "runs": 1
      },
      {
        "load": 1.5,
        "arrivals_per_s": 127.59,
        "policy": "continuous",
        "tokens_per_second": 6212.98,
        "p50_latency_s": 0.1592,
        "p95_latency_s": 0.3904,
        "p95_ttft_s": 0.0942,
        "output_tokens": 5206,
        "runs": 1
      }
    ],
    "load_description": "Poisson arrivals at fractions of the optimized engine's measured capacity (7404 tokens/s, 85.06 requests/s); fixed batching uses a zero group timeout.",
    "kernel_bench": {
      "device": "NVIDIA GH200 120GB",
      "compute_capability": "9.0",
      "timing": "CUDA events around repeated launches on one stream, after warm-up; microseconds per call",
      "run": "vista-1176854",
      "source_path": "results/vista-1176854/kernel-bench.json",
      "source_url": "https://github.com/AndrewYin04/llm-inference-engine/tree/main/docs/validation-results/vista-gh200-20261128",
      "rows": [
        {
          "phase": "decode",
          "rows": 1,
          "context": 128,
          "naive_us": 90.02,
          "fast_us": 6.15,
          "speedup": 14.65,
          "agrees": true,
          "outside_tolerance": 0
        },
        {
          "phase": "decode",
          "rows": 1,
          "context": 512,
          "naive_us": 353.68,
          "fast_us": 12.45,
          "speedup": 28.4,
          "agrees": true,
          "outside_tolerance": 0
        },
        {
          "phase": "decode",
          "rows": 1,
          "context": 1024,
          "naive_us": 754.92,
          "fast_us": 21.57,
          "speedup": 34.99,
          "agrees": true,
          "outside_tolerance": 0
        },
        {
          "phase": "decode",
          "rows": 1,
          "context": 2047,
          "naive_us": 1679.5,
          "fast_us": 40.57,
          "speedup": 41.4,
          "agrees": true,
          "outside_tolerance": 0
        },
        {
          "phase": "decode",
          "rows": 4,
          "context": 128,
          "naive_us": 90.28,
          "fast_us": 6.21,
          "speedup": 14.54,
          "agrees": true,
          "outside_tolerance": 0
        },
        {
          "phase": "decode",
          "rows": 4,
          "context": 512,
          "naive_us": 354.16,
          "fast_us": 12.64,
          "speedup": 28.02,
          "agrees": true,
          "outside_tolerance": 0
        },
        {
          "phase": "decode",
          "rows": 4,
          "context": 1024,
          "naive_us": 755.77,
          "fast_us": 21.95,
          "speedup": 34.44,
          "agrees": true,
          "outside_tolerance": 0
        },
        {
          "phase": "decode",
          "rows": 4,
          "context": 2047,
          "naive_us": 1681.27,
          "fast_us": 41.27,
          "speedup": 40.74,
          "agrees": true,
          "outside_tolerance": 0
        },
        {
          "phase": "decode",
          "rows": 16,
          "context": 128,
          "naive_us": 99.15,
          "fast_us": 6.47,
          "speedup": 15.31,
          "agrees": true,
          "outside_tolerance": 0
        },
        {
          "phase": "decode",
          "rows": 16,
          "context": 512,
          "naive_us": 519.78,
          "fast_us": 13.33,
          "speedup": 38.99,
          "agrees": true,
          "outside_tolerance": 0
        },
        {
          "phase": "decode",
          "rows": 16,
          "context": 1024,
          "naive_us": 1209.61,
          "fast_us": 30.2,
          "speedup": 40.06,
          "agrees": true,
          "outside_tolerance": 0
        },
        {
          "phase": "decode",
          "rows": 16,
          "context": 2047,
          "naive_us": 2813.82,
          "fast_us": 67.23,
          "speedup": 41.85,
          "agrees": true,
          "outside_tolerance": 0
        },
        {
          "phase": "prefill",
          "rows": 128,
          "context": 128,
          "naive_us": 108.79,
          "fast_us": 16.6,
          "speedup": 6.55,
          "agrees": true,
          "outside_tolerance": 0
        },
        {
          "phase": "prefill",
          "rows": 512,
          "context": 512,
          "naive_us": 1292.89,
          "fast_us": 118.34,
          "speedup": 10.93,
          "agrees": true,
          "outside_tolerance": 0
        }
      ]
    },
    "notes": [
      "All 64 requests arrive at t = 0 and compete for 16 KV-cache slots. EOS is ignored, so every configuration generates the same tokens.",
      "Prompts are random token IDs, so the generated text is meaningless and is not shown.",
      "Each replay is the median-throughput repeat of its configuration. Times are milliseconds from the start of the run, rounded to 0.01 ms.",
      "The engine logs admission, first-token and finish times per request, but not slot numbers. Slot lanes are reconstructed: a request takes the lowest free slot when it is admitted, and its slot frees when it finishes."
    ]
  },
  "fixture": {
    "run": "attention-fixture-1177696",
    "slurm_job": "1177696",
    "commit": "dea3e73",
    "device": "NVIDIA GH200 120GB",
    "operator": "Tu Duong",
    "source_path": "docs/validation-results/vista-gh200-20261128/attention-fixture-1177696",
    "source_url": "https://github.com/AndrewYin04/llm-inference-engine/tree/main/docs/validation-results/vista-gh200-20261128/attention-fixture-1177696",
    "stages": [
      {
        "stage": "env",
        "status": "PASS"
      },
      {
        "stage": "build",
        "status": "PASS"
      },
      {
        "stage": "contracts",
        "status": "PASS"
      }
    ],
    "reports": {
      "naive": {
        "cases": [
          {
            "atol": 0.02,
            "attention_us": 12.943999469280243,
            "batch_size": 1,
            "cache_elements_checked": 536870912,
            "cache_layout": "fixed per-slot/layer K and V regions; all unused elements checked",
            "cache_mismatches": 0,
            "case": "single-16",
            "context_lengths": [
              16
            ],
            "kernel": "naive",
            "kv_append_us": 2.7775999158620834,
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
            "attention_us": 89.92319703102112,
            "batch_size": 1,
            "cache_elements_checked": 536870912,
            "cache_layout": "fixed per-slot/layer K and V regions; all unused elements checked",
            "cache_mismatches": 0,
            "case": "single-128",
            "context_lengths": [
              128
            ],
            "kernel": "naive",
            "kv_append_us": 2.6528000831604004,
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
            "attention_us": 353.80640029907227,
            "batch_size": 1,
            "cache_elements_checked": 536870912,
            "cache_layout": "fixed per-slot/layer K and V regions; all unused elements checked",
            "cache_mismatches": 0,
            "case": "single-512",
            "context_lengths": [
              512
            ],
            "kernel": "naive",
            "kv_append_us": 2.6655999943614006,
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
            "attention_us": 1678.6975860595703,
            "batch_size": 1,
            "cache_elements_checked": 536870912,
            "cache_layout": "fixed per-slot/layer K and V regions; all unused elements checked",
            "cache_mismatches": 0,
            "case": "single-2047",
            "context_lengths": [
              2047
            ],
            "kernel": "naive",
            "kv_append_us": 2.590399980545044,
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
            "attention_us": 1674.6448516845703,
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
            "kernel": "naive",
            "kv_append_us": 2.5807999074459076,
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
            "attention_us": 1683.6175918579102,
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
            "kernel": "naive",
            "kv_append_us": 2.7424000203609467,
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
        "cuda_driver": 13040,
        "cuda_runtime": 12050,
        "device": "NVIDIA GH200 120GB",
        "fixture_version": 1,
        "iterations": 20,
        "kernel": "naive",
        "model_weights_required": false,
        "reference": "independent CPU contiguous history, stable softmax, BF16 rounding",
        "scope": "model-free KV append and decode attention",
        "status": "passed",
        "timing": "CUDA-event mean over repeated resident-data operations; excludes transfers and CPU reference",
        "warmup_iterations": 3
      },
      "fast": {
        "cases": [
          {
            "atol": 0.02,
            "attention_us": 4.817600175738335,
            "batch_size": 1,
            "cache_elements_checked": 536870912,
            "cache_layout": "fixed per-slot/layer K and V regions; all unused elements checked",
            "cache_mismatches": 0,
            "case": "single-16",
            "context_lengths": [
              16
            ],
            "kernel": "fast",
            "kv_append_us": 1.8783999606966972,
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
            "attention_us": 6.13120011985302,
            "batch_size": 1,
            "cache_elements_checked": 536870912,
            "cache_layout": "fixed per-slot/layer K and V regions; all unused elements checked",
            "cache_mismatches": 0,
            "case": "single-128",
            "context_lengths": [
              128
            ],
            "kernel": "fast",
            "kv_append_us": 1.8352000042796135,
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
            "attention_us": 12.396799772977829,
            "batch_size": 1,
            "cache_elements_checked": 536870912,
            "cache_layout": "fixed per-slot/layer K and V regions; all unused elements checked",
            "cache_mismatches": 0,
            "case": "single-512",
            "context_lengths": [
              512
            ],
            "kernel": "fast",
            "kv_append_us": 1.8303999677300453,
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
            "attention_us": 40.54880142211914,
            "batch_size": 1,
            "cache_elements_checked": 536870912,
            "cache_layout": "fixed per-slot/layer K and V regions; all unused elements checked",
            "cache_mismatches": 0,
            "case": "single-2047",
            "context_lengths": [
              2047
            ],
            "kernel": "fast",
            "kv_append_us": 1.8384000286459923,
            "layer": 0,
            "max_absolute_error": 3.0517578125e-05,
            "mean_absolute_error": 1.4901161193847656e-08,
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
            "attention_us": 40.78879952430725,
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
            "kernel": "fast",
            "kv_append_us": 1.85759998857975,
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
            "attention_us": 40.54720103740692,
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
            "kernel": "fast",
            "kv_append_us": 1.950399950146675,
            "layer": 15,
            "max_absolute_error": 0.0,
            "mean_absolute_error": 0.0,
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
        "cuda_driver": 13040,
        "cuda_runtime": 12050,
        "device": "NVIDIA GH200 120GB",
        "fixture_version": 1,
        "iterations": 20,
        "kernel": "fast",
        "model_weights_required": false,
        "reference": "independent CPU contiguous history, stable softmax, BF16 rounding",
        "scope": "model-free KV append and decode attention",
        "status": "passed",
        "timing": "CUDA-event mean over repeated resident-data operations; excludes transfers and CPU reference",
        "warmup_iterations": 3
      }
    },
    "report_sha256": {
      "naive": "47eef50437b82886a69b47df27086880cdc3fef6ee9c25f5533e94bbb57b7b66",
      "fast": "5b60316b60991e387437777ffe555d596840db27f63cd34880a97d7410e18710"
    }
  }
};
