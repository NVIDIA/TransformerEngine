# cuDNN normalization overlap regression

Run `TE_PATH=/path/to/te XML_LOG_DIR=/path/to/results bash qa/L1_cudnn_norm_overlap/test.sh`
on two otherwise idle B200 GPUs with 148 SMs each and peer native-atomic support.
Use CUDA EAGER module loading, cuDNN 9.31 or newer headers and runtime, and TE
built against cuDNN Frontend 1.36 or newer. The suite compiles a CUDA-only helper
using `nvcc`; it does not modify the installed TE library. An explicitly requested
suite fails on unsupported software or a non-B200 device rather than passing by
skipping every case. The launcher also requires two visible GPUs.

The single-GPU cases cover RMSNorm and LayerNorm with BF16 inputs and compact
MXFP8 row/column outputs, with additional FP16/FP32 numerical controls. A 48-SM
holder runs beside either a full-SM or 112-SM norm target, with a
five-second watchdog. The same tensor signature is first run with all SMs, then
with the SM margin, then with all SMs again to exercise plan-cache separation.
There are five holder iterations per case, plus hidden-8192 and no-holder controls.
Each case runs in a fresh process so environment-controlled backend selection is
unambiguous. Numerical checks use independent FP32 statistics and dequantized
outputs with the existing BF16/MXFP8 reference tolerances.

The two-GPU test uses CUDA IPC and system-scope atomics: each GPU's holder waits
for the other GPU's norm to complete. Gloo is used only for CPU setup/barriers;
this is a bounded resource-dependency test, not NCCL or original model training.
The watchdog makes a cooperative-launch regression fail instead of hanging CI.
The norm-side SM target alone is not evidence that overlap is safe.

JUnit results and per-process cuDNN/frontend logs are written under XML_LOG_DIR.
For additional launch evidence, an external CUPTI tracer can be preloaded, but
it is not a dependency of this suite. Run this launcher serially on reserved GPUs,
separately from the ordinary GPU-sharded L0 tests. Validate the original distributed
training workload separately before considering the end-to-end issue verified.

The existing L1 PyTorch distributed launcher also invokes this suite automatically
when at least two 148-SM SM100 GPUs and the required software are available.
Set NVTE_TEST_CUDNN_NORM_OVERLAP=1 there to require it, including capability checks,
or set it to 0 to disable this optional resource-sensitive coverage explicitly.

The production opt-out is controlled by
`NVTE_CUDNN_MXFP8_NORM_DISABLE_COOPERATIVE` (default 0), independently of SM margin.
The worker sets it to 1 for progress tests at margins 0 and 36, and separately
checks unset/0 no-holder controls. Each policy runs in a fresh process. Supported
input dtypes, both norm types and both peer-dependency problem sizes are covered.
An explicit request on unsupported dependencies must raise an error before any
holder starts; older dependencies are not a supported overlap-protection mode.
