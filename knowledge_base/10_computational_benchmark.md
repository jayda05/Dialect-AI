# Computational Benchmark | الكفاءة الحسابية

## Benchmark protocol

GPU:
NVIDIA GeForce RTX 3060 Laptop GPU

GPU memory:
6.0 GiB

Each model was evaluated using 100 development
samples, equally divided between English and Arabic.

Total measured generations:
900

## Performance results


### Seq2Seq LSTM

CPU latency:
90.3650 milliseconds.

GPU latency:
36.6654 milliseconds.

GPU speedup:
2.4646 times.

Peak allocated GPU memory:
134.9468 MiB.

CPU-GPU prediction consistency:
99.0000%.


### Scratch Transformer

CPU latency:
243.2485 milliseconds.

GPU latency:
173.9554 milliseconds.

GPU speedup:
1.3983 times.

Peak allocated GPU memory:
92.4424 MiB.

CPU-GPU prediction consistency:
100.0000%.


### mT5 + LoRA

CPU latency:
874.1061 milliseconds.

GPU latency:
647.8153 milliseconds.

GPU speedup:
1.3493 times.

Peak allocated GPU memory:
1163.8291 MiB.

CPU-GPU prediction consistency:
100.0000%.


## Which model is fastest?

The fastest single-response GPU model is
Seq2Seq LSTM, with average latency
36.6654 milliseconds.

أسرع نموذج في توليد الردود الفردية على GPU
هو Seq2Seq LSTM.

## Which model uses the least GPU memory?

The lowest measured single-response GPU memory
belongs to Scratch Transformer.

أقل نموذج في استهلاك ذاكرة GPU أثناء توليد
رد واحد هو Scratch Transformer.

## Group throughput


### Seq2Seq LSTM

Execution mode: Sequential within batch

Group size: 8

Grouped throughput:
17.3554 responses per second.

Throughput ratio:
0.6363 times.

Peak GPU memory:
127.6890 MiB.


### Scratch Transformer

Execution mode: True batched inference

Group size: 8

Grouped throughput:
14.3605 responses per second.

Throughput ratio:
2.4981 times.

Peak GPU memory:
122.6982 MiB.


### mT5 + LoRA

Execution mode: True batched inference

Group size: 8

Grouped throughput:
4.3610 responses per second.

Throughput ratio:
2.8251 times.

Peak GPU memory:
1245.9321 MiB.


## Benchmark limitations

LSTM group inference is sequential, while
Transformer and mT5 support true batching.

Timings are hardware-specific and depend on
generated response lengths.

GPU memory measures PyTorch allocations,
not total system VRAM.

## Sources

outputs/unified_evaluation/computational_cost/cpu_gpu_performance_comparison.csv
outputs/unified_evaluation/computational_cost/batch_benchmark_summary.csv
outputs/unified_evaluation/computational_cost/benchmark_manifest.json
