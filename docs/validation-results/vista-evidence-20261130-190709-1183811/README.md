# Report evidence: evidence-20261130-190709-1183811

Collected with `scripts/collect_evidence.sh` by AndrewYin04.
Code: `b2b49e8a537b663cefc4201a367fc46d25f1ce56`. Status of each part (part, status, job):

```
build	PASS	1183811
dtype	PASS	1183811
nsys	PASS	1183811
perf	PASS	1183811
cpu	PASS	1183811
```

PARTIAL means time ran out; finished runs are saved. Restore everything with:

```sh
cd docs/validation-results/vista-evidence-20261130-190709-1183811/archive && sha256sum -c SHA256SUMS && mkdir -p ../../../../results && cat evidence-20261130-190709-1183811.tar.gz.part-* | tar xzf - -C ../../../../results
```
