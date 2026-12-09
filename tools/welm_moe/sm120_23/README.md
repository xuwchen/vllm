# 原生 vLLM 的 SM120 WeLM MoE 正式交接版（23 库）

本目录对应单卡 RTX PRO 5000 72GB 上的正式交接包 `candidate23_sm120.tar.gz`。基座是 vLLM v0.24.0（`ee0da84ab9`）及项目的客户 deepstack 补丁，模型使用客户 FP8 checkpoint。最初的小批量专家投影移植自 `triple-mu/sglang-welm` 的 `f76fd456c38`，本项目完成了逐 token / 逐通道量化适配、SM120 投影、路由与运行时分派。这里的 23 统计 MoE 专用动态库文件数，一个库可以含多个 GPU kernel。vLLM 部分的许可证随包提供。[vLLM 许可证](LICENSE.vllm)

## 从哪里开始读

| 想了解的部分 | 代码入口 |
|---|---|
| 看一次专家 forward 选了哪条路径 | [triton_moe.py](overlay/vllm/model_executor/layers/fused_moe/experts/triton_moe.py) 的 `TritonExperts.apply`、[vertical_runtime.py](overlay/vllm/model_executor/layers/fused_moe/experts/vertical_runtime.py) |
| 看 top-8 路由与输入量化 | [route_quant.py](overlay/vllm/model_executor/layers/fused_moe/route_quant.py)、[mapped_route 对应的 CUDA](cuda/common/warp_route.cu) |
| 跟踪一个 gate/up 或 down 的实现 | 在 [kernels.json](kernels.json) 按库名查 `source` 和 `flags`。例如 4 行 gate/up 对应 [measured_decode4_gate](cuda/measured_decode4_gate/gate.cu)，4 行 down 对应 [four_w2_lane_cached_r96](cuda/four_w2_lane_cached_r96/four_lane_cached_r96.cu) |
| 查看权重布局、分派和辅助数据 | [experts/](overlay/vllm/model_executor/layers/fused_moe/experts/)、[专家排序代码](overlay/expert_ordering.py)、[专家频率](overlay/expert_frequency.json) |
| 对照实际部署的文件 | [moe_files.json](overlay/moe_files.json) 记录 49 个增量文件的正式哈希和适用的基座哈希 |

`cuda/` 收录正式构建所需的编译单元与头文件。多个库可共用同一份 CUDA 源码，并用不同宏、寄存器上限等参数生成。`overlay/` 保存原包的 Python、辅助数据、23 个已测二进制和清单，解压源码包后即可校验。模型权重及基础 vLLM 由运行环境提供。

## 校验、编译和打包

在本目录执行下面的命令。推荐使用 CUDA Toolkit 13.0（nvcc V13.0.88）、兼容的 C++ 编译器及 Python 3.11 或以上。机器码校验另需工具链的 `cuobjdump` 和 Python 包 `pyelftools`。编译与机器码比对均可离线执行。

```bash
python package.py
work=$(mktemp -d)
python build.py "$work/lib" --jobs 4
python verify_build.py "$work/lib" > "$work/rebuild.csv"
python package.py "$work/rebuilt.tar.gz" --built-dir "$work/lib"
```

只开发单库时，可用 `python build.py "$work/lib" --only measured_decode4_gate`；每个库有独立的编译日志。核对有意修改过的 CUDA 时，`verify_build.py` 会报告哪些设备指令节发生了变化。若要打出已测二进制的运行包，使用 `python package.py "$work/measured.tar.gz"`。请为每次打包选用新的输出文件名。

## 还原、回放和启动

在匹配的 vLLM 容器内从本目录运行。下面的 `archive` 可指向上一步生成的运行包，或已有的正式运行包。源码归档需先解压。还原程序先验基座哈希，再复制基础 vLLM 并应用增量文件，最后打印独立的导入目录。

```bash
archive="$work/rebuilt.tar.gz"
rt=$(env -u PYTHONPATH python restore.py "$archive") || exit 1
export PYTHONPATH="$rt" VLLM_WELM_DIRECT_MOE=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
model=/workspace/qwen3_omni/checkpoint/ptq
python check_outputs.py "$model"
vllm serve "$model" --served-model-name omni_w8a8 --host 127.0.0.1 --port 18012
```

`check_outputs.py` 用真实 checkpoint 第 0 层的权重、固定输入和路由，逐组比对输入和最终有效 BF16 行的 SHA-256。18 组覆盖 1、2 行的后继预测表分支和 48、88、112、120、144、248 行的 down scale 回退，共 3,004,416 个有效输出元素。[正式包参考哈希](validation/reference_outputs.csv)

## 交接验证

- 原正式运行归档 SHA-256 为 `486d5adb53297be18d060042614e99336a9e6f4543b0189f064188ef0a69e72f`。由本目录原样打出的运行包，解包后 49 个文件和清单共 50 个成员逐文件与原归档相同。
- 从本目录重新编译了 23 个库。23 个库的全局导出函数名集合与正式包一致；22 个含设备代码的库合计 914 个 SM120 设备指令节，逐节内容和数量相同。`vmm.so` 调用 CUDA Driver API 管理显存映射，设备指令节数为零。该比较覆盖设备机器码，宿主侧完整 ELF 的哈希可随构建环境变化。[逐库重编对比](validation/rebuild.csv)
- 已分别从原二进制和重编二进制构包、在匹配容器内还原并验证 vLLM 0.24.0 的导入路径和 23 个专用库。正式交接仍使用原实测包；其 16 QPS 两轮 P99 为 875.3、876.4 ms，25 库保留作回滚。
- 用重编包在原 SM120 容器执行了上面的 `check_outputs.py`。18/18 组输入和输出哈希均与正式包一致，共核对 3,004,416 个 BF16 元素。本次整理未重跑服务压测。[本次重编包回放结果](validation/rebuilt_outputs.txt)
