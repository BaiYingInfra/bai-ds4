# GB10 单路文本实验

此分支为 DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS 六片 GGUF 增加独立的 `bai-ds4-server` 目标。它使用 ds4 的分词、路由、注意力、KV 管理、生成循环和 HTTP 服务。实验仅覆盖 Linux ARM64、单卡 GB10、单会话、上下文上限 8192，无视觉、DSpark 或张量并行。

## 复现

准备 CUDA 工具链、GNU Make、GCC、Python 3.13、NumPy、psutil 和 llama.cpp 的 gguf-py 及 libggml-base.so。验证使用 llama.cpp 推理源码 64aa64d1d7ca47ea2c53e94766ae15333a495f51 对应的 ggml。指定编译产物目录和第一片的绝对路径。在本仓库根目录执行下列命令。准备目录必须是新路径，需要约 10 GiB 额外空间。

```sh
export GGML_LIB="$LLAMA_BUILD/bin"
export LD_LIBRARY_PATH="$GGML_LIB:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$LLAMA_SRC/gguf-py"
make -j8 CUDA_ARCH=sm_121 bai-ds4-server bai/check bai/layout
./bai/layout
./bai/check
python bai/prepare.py "$FIRST" "$WORK/pack"
python bai/bench.py "$WORK/pack/dense.gguf" "$WORK/run" >"$WORK/run.log"
```

单独启动可用 `./bai-ds4-server --cuda -m "$WORK/pack/dense.gguf" --ctx 8192 --port 21216`。默认仅监听本机。适配版自动从原片读取专家，勿叠加原生 `--ssd-streaming`。启动前检查可用内存，评测脚本要求至少 100 GiB 空闲余量，运行中低于 12 GiB 时停止服务。不要并行启动其他模型。

## 权重与内存

- 首片提供元数据和词表。转换器展开 Q8_0 词嵌入、Q6_K Engram 投影至 F16，将 BF16 张量和 F32 超连接矩阵转为 F16，部分 Q5_K、Q6_K 稠密层转为 Q8_0。合并的 Engram 门权用原乘积与全一向量表示。转换有舍入误差，未证明与原模型逐 token 等价。
- 保留第二至六片的符号链接。每层 384 个专家，从原片读出选中的 gate、up、down，按量化类型组合分池，通过 CUDA 映射的主机内存直接参与 MMVQ。每池至少容纳一整层，所有池累计上限 32 GiB。Q5_K Engram 按行读取。不得单独移动稠密文件或混用不同修订的分片。
- 每条请求只计客户端首个非空文本片段至收到 SSE 结束标记之间的时间，解码分子为生成数减一。脚本先校验算术，再发送两条不同前缀的 3000 token 请求，最后检查短问答。长输入默认最多生成 256 token，可指定 `--output-tokens 64`。保留服务日志、内存和功耗采样及输入输出哈希。测试不含全模型精度或多轮对话验收。

## 2026-12-17 实测

[原始记录](gb10-20261217)包括 SSE 请求摘要、服务日志（省去本机路径）、内存和 GPU 采样。时间单位为秒，内存采样的 idle 和 mem 依次记录总量、可用量和可用交换空间，单位为 GiB。power 中 gpu 的字段顺序见 bench.py 的 nvidia-smi 参数。

本轮启动 6.02 秒可见模型，首次算术用时 16.26 秒，包含初始化专家池。预热和正式请求均为 3000 输入、256 输出，前缀缓存均未命中。正式请求首字 38.31 秒，解码 6.82 token/s，进程峰值 RSS 55.01 GiB。文件缓存未清空。只验证了当前六片文本推理，层内投影数值检查通过 60 组，布局检查通过 384 组。
