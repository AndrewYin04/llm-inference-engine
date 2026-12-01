# Report evidence: evidence-20261130-172955-1183525

Collected with `scripts/collect_evidence.sh` by Aaron Cheng.
Code: `e85aa2605a6ad847a02005792b399101a65c2dca`. Status of each part (part, status, job):

```
build	PASS	1183525
cpu-core	PARTIAL	1183525
nsys	SKIP	1183525
repeat	PASS	1183525
ncu	PASS	1183525
perf	PASS	1183525
cpu-full	PARTIAL	1183525
```

PARTIAL means time ran out; finished runs are saved. Restore everything with:

```sh
cd docs/validation-results/vista-evidence-20261130-172955-1183525/archive && sha256sum -c SHA256SUMS && mkdir -p ../../../../results && cat evidence-20261130-172955-1183525.tar.gz.part-* | tar xzf - -C ../../../../results
```
