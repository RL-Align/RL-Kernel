# Bit-check reference for B200 (preflight check P14)

Same tool, sections, cuts and environment as [`../bitcheck-ref`](../bitcheck-ref/README.md), on one NVIDIA B200
(148 SMs, driver 580.126.20) with a `KERNEL_ALIGN_SM100=1` build. Status PASS, 121 digests per variant.

P14 picks the directory by compute capability. The files are separate because the contracts are separate. At this
revision all 121 digests of both variants equal the H100 files; no check relies on that.
