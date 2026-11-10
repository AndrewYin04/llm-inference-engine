# Fixed-batch scheduling demonstration

Rayaan's November 10 Vista run completed successfully: 8 requests, fixed batch
size 4, serial prefill, 544 generated tokens, 1,050.310741 ms processing time,
and 517.941956 output tokens/s. Model loading was separately 461.717089 ms.
Every request used the same short prompt, asking for 30 concurrent-C++ debugging
techniques, with alternating output limits of 8 and 128 tokens.

The CSV is transcribed from the supplied terminal table, rounded to two decimal
places. It is not the original JSONL artifact. Original model outputs and their
summary remain on Vista in the user's `results/fixed-batch-demo-*` directory.

![Request timeline](fixed-batch-timeline.png)

Requests 1 and 3 finished by 82.79 ms. The first request in group 2 did not begin
prefill until 550.78 ms, after group 1's final completion at 550.77 ms. Thus two
slots were free for approximately 468 ms while later requests remained queued.
This demonstrates the current admission policy, not whole-GPU idleness or a
measured continuous-batching improvement. Active intervals include waits and
shared batch steps, not exclusive GPU execution.

Suggested checkpoint wording:

> The fixed-batch baseline generated 544 tokens for eight requests on Vista.
> Short requests finished at approximately 83 ms, but the next group was admitted
> only at approximately 551 ms. This illustrates an opportunity to refill freed
> slots through continuous batching. Its performance benefit remains to be measured.

This scheduling run is separate from the longer-prompt numerical investigation:
the 473-token prefill exceeded the current logit tolerance despite matching the
reference greedy token. That discrepancy remains unresolved; no tolerance was
changed. Earlier short-prompt numerical checks remain evidence for their tested
inputs, not universal numerical agreement.

Render the PNG and PDF with Matplotlib using `python plot_timeline.py` from any
directory. The chart locates its CSV relative to this script.
