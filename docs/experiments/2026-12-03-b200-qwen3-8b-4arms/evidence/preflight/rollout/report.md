# QoreRL environment_preflight

Result: **passed**

- **pass · native_backend**: Expected Megatron + vLLM, not CPU simulation.
- **pass · visible_gpus**: Visible 1; required 1 for role=rollout.
- **pass · packages**: Versions recorded; presence is not ABI compatibility.
- **pass · native_format**: mxfp8 hardware and TE API checks passed.

## Not assessed

- Model loading and engine ABI compatibility
- Memory coexistence under load
- Native forward/backward execution
- Numerical correctness and learning quality
