"""Prepare a dense ds4 companion. Keep routed experts and Engram on the source SSD."""

import ctypes as c
import itertools
import math
import sys
from pathlib import Path

import gguf
import numpy as np

Q = gguf.GGMLQuantizationType
V = gguf.GGUFValueType


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metadata(reader, writer):
    def get(key):
        return reader.fields["deepseek41." + key].contents()

    for key, field in reader.fields.items():
        if key.startswith("tokenizer.ggml.") or key == "general.name":
            writer.add_key_value(key, field.contents(), *field.types)
    writer.add_string("bai.external", "ds41-ud-v1")
    p = "deepseek41."
    writer.add_uint32(
        p + "vocab_size", len(reader.fields["tokenizer.ggml.tokens"].data)
    )
    for line in """
hidden_size embedding_length
moe_intermediate_size expert_feed_forward_length
num_hidden_layers block_count
num_attention_heads attention.head_count
num_key_value_heads attention.head_count_kv
head_dim attention.key_length
qk_rope_head_dim rope.dimension_count
q_lora_rank attention.q_lora_rank
o_lora_rank attention.output_lora_rank
o_groups attention.output_group_count
n_routed_experts expert_count
n_shared_experts expert_shared_count
num_experts_per_tok expert_used_count
max_position_embeddings context_length
sliding_window attention.sliding_window
index_n_heads attention.indexer.head_count
index_head_dim attention.indexer.key_length
index_topk attention.indexer.top_k
candidate_source_layer_id attention.indexer.candidate_source_layer
candidate_topk_blocks attention.indexer.candidate_top_k_blocks
candidate_block_size attention.indexer.candidate_block_size
hc_mult hyper_connection.count
hc_sinkhorn_iters hyper_connection.sinkhorn_iterations
rope_theta rope.freq_base
compress_rope_theta attention.compress_rope_freq_base
engram.compressed_vocab_size engram.compressed_vocab_size
engram.pad_id engram.pad_token_id
""".strip().splitlines():
        name, src = line.split()
        writer.add_uint32(p + name, int(get(src)))
    for name, src in {
        "rms_norm_eps": "attention.layer_norm_rms_epsilon",
        "hc_eps": "hyper_connection.epsilon",
        "routed_scaling_factor": "expert_weights_scale",
        "rope_scaling.factor": "rope.scaling.factor",
        "rope_scaling.beta_fast": "rope.scaling.yarn_beta_fast",
        "rope_scaling.beta_slow": "rope.scaling.yarn_beta_slow",
        "rope_scaling.original_max_position_embeddings": "rope.scaling.original_context_length",
    }.items():
        writer.add_float32(p + name, get(src))
    clamps = get("swiglu_clamp_exp") + get("swiglu_clamp_shexp")
    require(
        len(set(clamps)) == 1 and get("expert_gating_func") == 4, "unsupported gate"
    )
    writer.add_float32(p + "swiglu_limit", clamps[0])
    writer.add_string(p + "scoring_func", "sqrtsoftplus")
    writer.add_string(p + "hidden_act", "silu")
    writer.add_string(p + "topk_method", "noaux_tc")
    writer.add_bool(p + "norm_topk_prob", get("expert_weights_norm"))
    primes = get("ple.head_vocab_sizes")
    require(
        get("ple.head_offsets") == list(itertools.accumulate(primes, initial=0))[:-1],
        "noncontiguous Engram offsets",
    )
    writer.add_string(p + "engram.encoding", "external_q5_k")
    for name, values in {
        "engram.primes": primes,
        "engram.rows": [sum(primes[:24]), sum(primes[24:])],
        "engram.layer_ids": get("ple.layers"),
        "engram.token_map": get("engram.token_map"),
        "kv_source_layer_ids": get("attention.kv_source_layers"),
        "index_source_layer_ids": get("attention.indexer.source_layers"),
        "compress_ratios": get("attention.compress_ratios")[: get("block_count")],
    }.items():
        writer.add_key_value(p + name, values, V.ARRAY, V.UINT32)
    writer.add_key_value(
        p + "engram.multipliers", get("ple.layer_multipliers"), V.ARRAY, V.UINT64
    )


def convert(t, target, lib):
    if target == t.tensor_type:
        return t.data
    if t.tensor_type == Q.F32:
        return t.data.astype(np.float16)
    if t.tensor_type == Q.BF16:
        return (
            (t.data.view(np.uint16).astype(np.uint32) << 16)
            .view(np.float32)
            .astype(np.float16)
        )
    require(t.tensor_type in (Q.Q5_K, Q.Q6_K, Q.Q8_0), t.name)
    src = getattr(
        lib, "dequantize_row_" + t.tensor_type.name.lower().replace("_k", "_K")
    )
    f = np.empty(t.n_elements, np.float32)
    src(c.c_void_p(t.data.ctypes.data), c.c_void_p(f.ctypes.data), c.c_int64(f.size))
    if target == Q.F16:
        return f.astype(np.float16)
    dst = np.empty(f.size // 32 * 34, np.uint8)
    lib.quantize_row_q8_0_ref(
        c.c_void_p(f.ctypes.data), c.c_void_p(dst.ctypes.data), c.c_int64(f.size)
    )
    return dst


def prepare(first, out):
    suffix = "-00001-of-00006.gguf"
    require(first.name.endswith(suffix), "expected first of six shards")
    out.mkdir()
    writer = gguf.GGUFWriter(out / "dense.gguf", "deepseek41")
    tensors = {}
    for i in range(6):
        path = first.with_name(
            first.name.removesuffix(suffix) + f"-{i + 1:05}-of-00006.gguf"
        )
        reader = gguf.GGUFReader(path)
        require(
            reader.fields["split.no"].contents() == i
            and reader.fields["split.count"].contents() == 6,
            f"invalid shard {i}",
        )
        if i == 0:
            require(
                reader.fields["general.architecture"].contents() == "deepseek41",
                "architecture",
            )
            metadata(reader, writer)
        else:
            (out / f"dense.gguf.{i + 1}").symlink_to(path.resolve())
        for t in reader.tensors:
            require(
                t.name not in tensors
                and t.data_offset + t.n_bytes <= path.stat().st_size,
                t.name,
            )
            tensors[t.name] = t
    require(
        len(tensors) == reader.fields["split.tensors.count"].contents(),
        "incomplete tensor set",
    )
    plan = []
    for name, t in tensors.items():
        if "_exps.weight" in name or name == "per_layer_token_embd.weight":
            continue
        target = t.tensor_type
        if "engram_gate.weight" in name:
            require(target == Q.F32, name)
            name = name.replace("engram_gate", "engram_q_norm")
            plan.append((name.replace("_q_norm", "_k_norm"), None, target, t.shape))
        elif (
            name == "token_embd.weight"
            or "engram_kv" in name
            or "hc_" in name
            and "_fn." in name
            or target == Q.BF16
        ):
            target = Q.F16
        elif target in (Q.Q5_K, Q.Q6_K):
            target = Q.Q8_0
        plan.append((name, t, target, t.shape))
    for name, t, target, shape in plan:
        block, size = gguf.GGML_QUANT_SIZES[target]
        writer.add_tensor_info(
            name,
            tuple(map(int, reversed(shape))),
            np.dtype("f4"),
            math.prod(map(int, shape)) // block * size,
            target,
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    lib = c.CDLL("libggml-base.so")
    for name, t, target, shape in plan:
        writer.write_tensor_data(
            np.ones(shape, np.float32) if t is None else convert(t, target, lib)
        )
    writer.close()
    print(len(tensors), "source tensors,", len(plan), "dense tensors")


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
