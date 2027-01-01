<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->


# Base Layer Error Classification

Used to classify Run A (native baseline) failures before blaming the FlagOS stack.

| Layer | Typical signals | Next step |
|---|---|---|
| L0 Device/driver | `driver`, `device not found`, vendor SMI tool fails | Fix host driver / container device mount first |
| L1 PyTorch / vendor SDK | `torch_npu`, `torch_musa`, `c10`, ABI mismatch | Align container PyTorch with vendor SDK image |
| L2 vLLM native | `vllm._C` missing on NVIDIA, CUDA OOM at init, tokenizer error | Use correct official CUDA vs `empty` build for vendor |
| L3 Model/checkpoint | missing `config.json`, `safetensors` shard error, `model_type` unknown | Verify model revision and target vLLM model support |
| L4 Serving API | `/health` timeout, `/v1/completions` non-200, port conflict | Check `log_tail` for bind conflict or worker crash |

If Run A fails at L0–L4, report `recommended_stack: none` and stop pipeline rather than
proceeding to FlagOS stack tuning.
