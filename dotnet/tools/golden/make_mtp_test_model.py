"""Builds the tiny text-only .litertlm test model with an MTP drafter that upstream's LiteRT-LM engine runs with
speculative decoding on CPU (tests/golden/speculative/README.md describes the layout the C# port must follow).

The LLM is the Gemma 3n-style test LLM of make_multimodal_gemma4_test_model.py (embedding inputs, per-layer embeddings,
KV cache of 512 entries) with two additions that speculative decoding needs:
  - `decode` also returns `activations` [1, 1, 32], the hidden state of its row (before the final norm), and
  - `verify` (W = 4) and `verify_2` (W = 2) signatures: the inputs of a prefill of W tokens, and the outputs `logits`
    [1, W, 512] and `activations` [1, W, 32] of every row.
tf_lite_mtp_drafter (one signature, `mtp_drafter`): activations [1, 1, 64] (the token embedding followed by the base
model's activation), input_pos [1], mask [1, 1, 1, 512] and the base model's KV cache kv_cache_{k,v}_{0,1} (read only)
-> logits [1, 1, 512], projected_activations [1, 1, 32]. Its logits favour the token whose embedding it was given (so
drafts repeat the previous token, which the base model often does) plus an attention read of layer 0's KV cache.
Stop tokens: 1, <|end|> and the two-token sequence "del" "del" (a piece the greedy replies repeat), which can end a
turn in the middle of a speculative round.

Usage (the TensorFlow venv of make_multimodal_test_model.py; `protoc` and `flatc` on PATH or in $PROTOC / $FLATC):
  python make_mtp_test_model.py <repo root> <output .litertlm> [--keep <dir>]
"""
import argparse
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_multimodal_test_model import prepare_builder, to_tflite  # noqa: E402
from make_multimodal_gemma4_test_model import GENERIC_TEMPLATE, escape, train_tokenizer  # noqa: E402

SEED = 20261232
VOCAB = 512
D = 32
LAYERS = 2
PLE = 8
HD = 32
FF = 64
CTX = 512
PREFILL_LENGTHS = [8, 32, 128]
VERIFY_WIDTHS = {"verify": 4, "verify_2": 2}
EMB_SCALE = 0.3
WO_SCALE = 0.5
ATTN_SCALE = 0.5
SPECIAL = ["<|user|>", "<|assistant|>", "<|system|>", "<|end|>"]
STOP = "<|end|>"
REPEATED_STOP_PIECE = "del"


def build_models(work, sp):
    import tensorflow as tf

    rng = np.random.default_rng(SEED)

    def w(*shape, scale=None):
        scale = (1.0 / np.sqrt(shape[0])) if scale is None else scale
        return tf.constant((rng.standard_normal(shape) * scale).astype(np.float32))

    emb_np = (rng.standard_normal((VOCAB, D)) * EMB_SCALE).astype(np.float32)
    emb_table = tf.constant(emb_np)
    ple_table = w(VOCAB, LAYERS * PLE, scale=1.0)
    pos_table = w(CTX, D, scale=0.5)
    layers = []
    for _ in range(LAYERS):
        layers.append(dict(g1=tf.constant(np.ones(D, np.float32)), wp=w(PLE, D), wq=w(D, HD), wk=w(D, HD),
                           wv=w(D, HD), wo=w(HD, D, scale=WO_SCALE), g2=tf.constant(np.ones(D, np.float32)),
                           w1=w(D, FF), w2=w(FF, D)))
    w_out = w(D, VOCAB, scale=1.0)
    bias = np.zeros(VOCAB, np.float32)
    for i in range(VOCAB):
        if sp.is_control(i) or sp.is_unknown(i) or sp.is_byte(i) or sp.id_to_piece(i) in SPECIAL:
            bias[i] = -30.0
    b_out = tf.constant(bias)

    def rms_norm(x, g):
        return x * tf.math.rsqrt(tf.reduce_mean(x * x, axis=-1, keepdims=True) + 1e-6) * g

    def llm(embeddings, ple, input_pos, mask, kv, logits):
        t = embeddings.shape[1]
        h = embeddings[0] + tf.gather(pos_table, input_pos)
        valid = tf.logical_or(tf.equal(tf.range(t), 0), input_pos > 0)
        onehot = tf.cast(tf.logical_and(tf.equal(input_pos[:, None], tf.range(CTX)[None, :]), valid[:, None]),
                         tf.float32)
        keep = 1.0 - tf.reduce_max(onehot, axis=0)
        out = {}
        for i, p in enumerate(layers):
            h = h + tf.matmul(ple[0, :, i, :], p["wp"])
            n = rms_norm(h, p["g1"])
            q, k, vv = tf.matmul(n, p["wq"]), tf.matmul(n, p["wk"]), tf.matmul(n, p["wv"])
            ck = kv[f"kv_cache_k_{i}"][0, 0] * keep[:, None] + tf.matmul(onehot, k, transpose_a=True)
            cv = kv[f"kv_cache_v_{i}"][0, 0] * keep[:, None] + tf.matmul(onehot, vv, transpose_a=True)
            out[f"kv_cache_k_{i}"] = ck[None, None]
            out[f"kv_cache_v_{i}"] = cv[None, None]
            s = tf.matmul(q, ck, transpose_b=True) * ATTN_SCALE + mask[0, 0]
            a = tf.matmul(tf.nn.softmax(s, axis=-1), cv)
            h = h + tf.matmul(a, p["wo"])
            n2 = rms_norm(h, p["g2"])
            h = h + tf.matmul(tf.nn.relu(tf.matmul(n2, p["w1"])), p["w2"])
        if logits:
            hn = rms_norm(h, 1.0)
            out["logits"] = tf.reshape(tf.matmul(hn, w_out) + b_out, [1, t, VOCAB])
            out["activations"] = h[None]
        return out

    names = [f"kv_cache_{c}_{i}" for i in range(LAYERS) for c in "kv"]

    def llm_fn(t, logits):
        specs = [tf.TensorSpec([1, t, D], tf.float32, name="embeddings"),
                 tf.TensorSpec([1, t, LAYERS, PLE], tf.float32, name="per_layer_embeddings"),
                 tf.TensorSpec([t], tf.int32, name="input_pos"),
                 tf.TensorSpec([1, 1, t, CTX], tf.float32, name="mask")]
        specs += [tf.TensorSpec([1, 1, CTX, HD], tf.float32, name=n) for n in names]
        src = (f"def f(embeddings, per_layer_embeddings, input_pos, mask, {', '.join(names)}):\n"
               f"    return llm(embeddings, per_layer_embeddings, input_pos, mask, "
               f"{{{', '.join(f'{n!r}: {n}' for n in names)}}}, logits)\n")
        scope = {"llm": llm, "logits": logits}
        exec(src, scope)  # noqa: S102
        return tf.function(scope["f"], input_signature=specs)

    models = {}
    m = tf.Module()
    sigs = {}
    for t in PREFILL_LENGTHS:
        fn = llm_fn(t, logits=False)
        setattr(m, f"prefill_{t}", fn)
        sigs[f"prefill_{t}"] = fn.get_concrete_function()
    fn = llm_fn(1, logits=True)
    m.decode = fn
    sigs["decode"] = fn.get_concrete_function()
    for key, width in VERIFY_WIDTHS.items():
        fn = llm_fn(width, logits=True)
        setattr(m, key, fn)
        sigs[key] = fn.get_concrete_function()
    models["tf_lite_prefill_decode"] = to_tflite(m, sigs, work, "prefill_decode")

    def single(name, fn, specs, key="serving_default"):
        mod = tf.Module()
        mod.f = tf.function(fn, input_signature=specs)
        models[name] = to_tflite(mod, {key: mod.f.get_concrete_function()}, work, name)

    single("tf_lite_embedder",
           lambda token_ids: {"embeddings": tf.reshape(tf.gather(emb_table, token_ids[0]), [1, 1, D])},
           [tf.TensorSpec([1, 1], tf.int32, name="token_ids")])
    single("tf_lite_per_layer_embedder",
           lambda token_ids: {"embeddings": tf.reshape(tf.gather(ple_table, token_ids[0]), [1, 1, LAYERS, PLE])},
           [tf.TensorSpec([1, 1], tf.int32, name="token_ids")])

    # The drafter.
    wd1, wd2 = w(D, D), w(D, D)
    wdq = w(D, HD)
    wdo = w(HD, D, scale=WO_SCALE)
    emb_t = tf.constant(emb_np.T.copy())

    def drafter(activations, input_pos, mask, kv_cache_k_0, kv_cache_v_0, kv_cache_k_1, kv_cache_v_1):
        x = activations[0]  # [1, 2D]
        e, a = x[:, :D], x[:, D:]
        h = tf.tanh(tf.matmul(e, wd1) + tf.matmul(a, wd2) + tf.gather(pos_table, input_pos))
        s = tf.matmul(tf.matmul(h, wdq), kv_cache_k_0[0, 0], transpose_b=True) * ATTN_SCALE + mask[0, 0]
        att = tf.matmul(tf.nn.softmax(s, axis=-1), kv_cache_v_0[0, 0])
        h2 = h + tf.matmul(att, wdo) + 0.0 * tf.reduce_sum(kv_cache_k_1[0, 0, :1] + kv_cache_v_1[0, 0, :1])
        logits = tf.matmul(e, emb_t) * 4.0 + tf.matmul(rms_norm(h2, 1.0), w_out) * 0.5 + b_out
        return {"logits": tf.reshape(logits, [1, 1, VOCAB]), "projected_activations": h2[None]}

    single("tf_lite_mtp_drafter", drafter,
           [tf.TensorSpec([1, 1, 2 * D], tf.float32, name="activations"),
            tf.TensorSpec([1], tf.int32, name="input_pos"),
            tf.TensorSpec([1, 1, 1, CTX], tf.float32, name="mask")]
           + [tf.TensorSpec([1, 1, CTX, HD], tf.float32, name=n) for n in ["kv_cache_k_0", "kv_cache_v_0",
                                                                             "kv_cache_k_1", "kv_cache_v_1"]],
           key="mtp_drafter")
    return models


def metadata_textproto(sp):
    stop = sp.piece_to_id(STOP)
    # A two-token stop sequence of a piece that the greedy replies repeat ("del del"), so that a speculative round can
    # end a turn in the middle of its tokens.
    rep = sp.piece_to_id(REPEATED_STOP_PIECE)
    assert sp.id_to_piece(rep) == REPEATED_STOP_PIECE, REPEATED_STOP_PIECE
    return f"""start_token {{ token_ids {{ ids: 2 }} }}
stop_tokens {{ token_ids {{ ids: 1 }} }}
stop_tokens {{ token_ids {{ ids: {stop} }} }}
stop_tokens {{ token_str: "{STOP}" }}
stop_tokens {{ token_ids {{ ids: {rep} ids: {rep} }} }}
max_num_tokens: {CTX}
llm_model_type {{ generic_model {{}} }}
jinja_prompt_template: "{escape(GENERIC_TEMPLATE)}"
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("output")
    ap.add_argument("--keep", help="also copy the .tflite / tokenizer / metadata files here")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    work = tempfile.mkdtemp(prefix="mtp_model_")
    try:
        tok_path, sp = train_tokenizer(work, SPECIAL)
        models = build_models(work, sp)
        meta = os.path.join(work, "llm_metadata.textproto")
        with open(meta, "w", encoding="utf-8") as f:
            f.write(metadata_textproto(sp))
        prepare_builder(root, work)
        from litert_lm_builder import litertlm_builder

        b = litertlm_builder.LitertLmFileBuilder()
        b.add_system_metadata(litertlm_builder.Metadata(key="Authors", value="LiteRT-LM C# port test model",
                                                        dtype=litertlm_builder.DType.STRING))
        b.add_llm_metadata(meta)
        b.add_sentencepiece_tokenizer(tok_path)
        for model_type, path in models.items():
            b.add_tflite_model(path, model_type)
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "wb") as f:
            b.build(f, weights_in_model_graph=True)
        if args.keep:
            os.makedirs(args.keep, exist_ok=True)
            for p in list(models.values()) + [tok_path, meta]:
                shutil.copy(p, args.keep)
        print(f"{args.output}: {os.path.getsize(args.output)} bytes")
        for model_type, path in models.items():
            print(f"  {model_type}: {os.path.getsize(path)} bytes")
        for i in range(4, 4 + len(SPECIAL)):
            print(f"  id {i}: {sp.id_to_piece(i)}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
