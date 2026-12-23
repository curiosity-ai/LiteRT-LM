"""Builds a tiny multimodal (text + image + audio) Gemma 3n-style .litertlm test model that upstream's LiteRT-LM engine
runs end to end on CPU (see tests/golden/multimodal/README.md for the layout the C# port must follow).

Every TFLite section is a few KB of random but fixed float32 weights (numpy seed below), converted with TensorFlow's
TFLite converter; the sections are packed with upstream's builder (python/litert_lm_builder). The tokenizer is a small
SentencePiece BPE model trained here (byte fallback, Gemma-style control and user-defined special tokens), so every
token id indexes the embedders, which cover the whole vocabulary.

Sections (model_type -> signature: inputs -> outputs):
  LlmMetadataProto     gemma3n model type, 64x64 image tensor, stop tokens, Gemma 3n chat template
  SP_Tokenizer         512 pieces
  tf_lite_prefill_decode  prefill_8 / prefill_32 / decode:
                       embeddings [1,T,32] f32, per_layer_embeddings [1,T,2,8] f32, input_pos [T] i32,
                       mask [1,1,T,256] f32, kv_cache_{k,v}_{0,1} [1,1,256,32] f32
                       -> kv_cache_{k,v}_{0,1} (+ logits [1,1,512] for decode)
  tf_lite_embedder     serving_default: token_ids [1,1] i32 -> embeddings [1,1,32]
  tf_lite_per_layer_embedder  serving_default: token_ids [1,1] i32 -> embeddings [1,1,2,8]
  tf_lite_vision_encoder  serving_default: images [1,64,64,3] f32 -> features [1,16,16]
  tf_lite_vision_adapter  serving_default: features [1,16,16] -> mm_embedding [1,16,32]
  tf_lite_end_of_vision   serving_default: () -> embedding [1,1,32]
  tf_lite_audio_encoder_hw  serving_default: src_inputs [1,128,128] f32, mask [1,128] bool
                       -> features [1,4,16], mask_out [1,4] bool
  tf_lite_audio_adapter   serving_default: features [1,4,16], mask [1,4] bool -> mm_embedding [1,4,32]
  tf_lite_end_of_audio    serving_default: () -> embedding [1,1,32]

Usage (TensorFlow venv with `tensorflow-cpu ai-edge-litert numpy sentencepiece flatbuffers protobuf`; `protoc` and
`flatc` on PATH or in $PROTOC / $FLATC, to generate the builder's pb2 / flatbuffer modules, e.g.
`apt-get install protobuf-compiler` and flatc from https://github.com/google/flatbuffers/releases, v25.2.10):
  python make_multimodal_test_model.py <repo root> <output .litertlm> [--keep <dir for the .tflite files>]
e.g.
  /tmp/venv/bin/python dotnet/tools/golden/make_multimodal_test_model.py . \
      dotnet/tests/golden/multimodal/multimodal_test.litertlm
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

SEED = 20261222
VOCAB = 512
D = 32  # model dimension
LAYERS = 2
PLE = 8  # per-layer embedding dimension
HD = 32  # single attention head, head dimension
FF = 64
CTX = 256  # KV cache entries = max_num_tokens
PREFILL_LENGTHS = [8, 32]
IMG = 64  # image_tensor_height / width
POOL = 16  # vision encoder average-pool window -> (64 / 16)^2 = 16 image tokens
DV = 16  # vision encoder feature dimension
MEL = 128  # USM mel bins
AUDIO_FRAMES = 128  # spectrogram frames per audio encoder call
AUDIO_TOKENS = 4  # audio tokens per encoder call (shrink factor 32)
DA = 16  # audio encoder feature dimension

# Weight scales chosen so that attention (and so the image / audio embeddings) visibly steers the replies.
EMB_SCALE = 0.3
WO_SCALE = 0.5
ATTN_SCALE = 0.5  # multiplies q . k (instead of 1 / sqrt(HD))

SPECIAL_TOKENS = ["<start_of_turn>", "<end_of_turn>", "<start_of_image>", "<end_of_image>", "<start_of_audio>",
                  "<end_of_audio>", "<image_soft_token>", "<audio_soft_token>"]

CORPUS = """The quick brown fox jumps over the lazy dog.
What is in this picture? Describe the image in detail.
Listen to the audio and tell me what you hear.
A red apple sits on a wooden table next to a green leaf.
The weather today is sunny with a light breeze from the west.
Please summarize the following text in one sentence.
Hello, how are you doing today? I am fine, thank you.
Translate this sentence into French and German.
The cat sat on the mat and looked out of the window.
Music, speech, birds and rain are all different kinds of sound.
Colors such as red, blue, green, yellow and purple appear in many images.
Count the objects in the photo and name each one.
Have a wonderful day and see you tomorrow morning.
Numbers like one, two, three, 42 and 2026 are also text.
The model reads text, looks at images and listens to audio clips.
"""

FLATC = os.environ.get("FLATC", "flatc")
PROTOC = os.environ.get("PROTOC", "protoc")
GEMMA3N_TEMPLATE = "runtime/components/testdata/google-gemma-3n-e2b-it.jinja"


def train_tokenizer(work):
    import sentencepiece as spm

    corpus = os.path.join(work, "corpus.txt")
    with open(corpus, "w", encoding="utf-8") as f:
        for _ in range(20):
            f.write(CORPUS)
    prefix = os.path.join(work, "tok")
    spm.SentencePieceTrainer.train(
        input=corpus, model_prefix=prefix, model_type="bpe", vocab_size=VOCAB, character_coverage=1.0,
        byte_fallback=True, pad_id=0, eos_id=1, bos_id=2, unk_id=3, pad_piece="<pad>", eos_piece="<eos>",
        bos_piece="<bos>", unk_piece="<unk>", user_defined_symbols=SPECIAL_TOKENS, split_digits=True,
        num_threads=1, hard_vocab_limit=True, add_dummy_prefix=False, remove_extra_whitespaces=False,
        normalization_rule_name="identity", minloglevel=2)
    sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
    assert sp.vocab_size() == VOCAB, sp.vocab_size()
    return prefix + ".model", sp


def to_tflite(module, signatures, work, name):
    import tensorflow as tf

    path = os.path.join(work, name + "_saved")
    tf.saved_model.save(module, path, signatures=signatures)
    converter = tf.lite.TFLiteConverter.from_saved_model(path, signature_keys=list(signatures))
    data = converter.convert()
    out = os.path.join(work, name + ".tflite")
    with open(out, "wb") as f:
        f.write(data)
    return out


def build_models(work, sp):
    import tensorflow as tf

    rng = np.random.default_rng(SEED)

    def w(*shape, scale=None):
        scale = (1.0 / np.sqrt(shape[0])) if scale is None else scale
        return tf.constant((rng.standard_normal(shape) * scale).astype(np.float32))

    emb_table = w(VOCAB, D, scale=EMB_SCALE)
    ple_table = w(VOCAB, LAYERS * PLE, scale=1.0)
    pos_table = w(CTX, D, scale=0.5)
    layers = []
    for _ in range(LAYERS):
        layers.append(dict(g1=tf.constant(np.ones(D, np.float32)), wp=w(PLE, D), wq=w(D, HD), wk=w(D, HD),
                           wv=w(D, HD), wo=w(HD, D, scale=WO_SCALE), g2=tf.constant(np.ones(D, np.float32)),
                           w1=w(D, FF),
                           w2=w(FF, D)))
    w_out = w(D, VOCAB, scale=1.0)
    # Keep control, special, unknown and byte-fallback pieces out of the replies.
    bias = np.zeros(VOCAB, np.float32)
    for i in range(VOCAB):
        if sp.is_control(i) or sp.is_unknown(i) or sp.is_byte(i) or sp.id_to_piece(i) in SPECIAL_TOKENS:
            bias[i] = -30.0
    b_out = tf.constant(bias)
    end_of_vision = w(1, 1, D, scale=1.0)
    end_of_audio = w(1, 1, D, scale=1.0)
    vis_w1 = w(3, DV, scale=2.0)
    vis_b1 = w(DV, scale=0.5)
    vis_pos = w(16, DV, scale=0.5)
    vis_w2 = w(DV, D, scale=1.0)
    aud_w1 = w(MEL, DA, scale=0.3)
    aud_b1 = w(DA, scale=0.5)
    aud_w2 = w(DA, D, scale=1.0)

    def rms_norm(x, g):
        return x * tf.math.rsqrt(tf.reduce_mean(x * x, axis=-1, keepdims=True) + 1e-6) * g

    def llm(embeddings, ple, input_pos, mask, kv, logits):
        t = embeddings.shape[1]
        h = embeddings[0] + tf.gather(pos_table, input_pos)  # [T, D]
        # One-hot KV-cache write. Padded prefill rows have position 0 (only row 0 can really be at position 0).
        valid = tf.logical_or(tf.equal(tf.range(t), 0), input_pos > 0)
        onehot = tf.cast(tf.logical_and(tf.equal(input_pos[:, None], tf.range(CTX)[None, :]), valid[:, None]),
                         tf.float32)  # [T, CTX]
        keep = 1.0 - tf.reduce_max(onehot, axis=0)  # [CTX]
        out = {}
        for i, p in enumerate(layers):
            h = h + tf.matmul(ple[0, :, i, :], p["wp"])
            n = rms_norm(h, p["g1"])
            q, k, v = tf.matmul(n, p["wq"]), tf.matmul(n, p["wk"]), tf.matmul(n, p["wv"])
            ck = kv[f"kv_cache_k_{i}"][0, 0] * keep[:, None] + tf.matmul(onehot, k, transpose_a=True)
            cv = kv[f"kv_cache_v_{i}"][0, 0] * keep[:, None] + tf.matmul(onehot, v, transpose_a=True)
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
        return out

    def llm_fn(t, logits):
        specs = [tf.TensorSpec([1, t, D], tf.float32, name="embeddings"),
                 tf.TensorSpec([1, t, LAYERS, PLE], tf.float32, name="per_layer_embeddings"),
                 tf.TensorSpec([t], tf.int32, name="input_pos"),
                 tf.TensorSpec([1, 1, t, CTX], tf.float32, name="mask")]
        names = [f"kv_cache_{c}_{i}" for i in range(LAYERS) for c in "kv"]
        specs += [tf.TensorSpec([1, 1, CTX, HD], tf.float32, name=n) for n in names]

        # SavedModel signatures need named parameters (no *args), so the function is generated.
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
    models["tf_lite_prefill_decode"] = to_tflite(m, sigs, work, "prefill_decode")

    def single(name, fn, specs):
        mod = tf.Module()
        mod.f = tf.function(fn, input_signature=specs)
        models[name] = to_tflite(mod, {"serving_default": mod.f.get_concrete_function()}, work, name)

    single("tf_lite_embedder",
           lambda token_ids: {"embeddings": tf.reshape(tf.gather(emb_table, token_ids[0]), [1, 1, D])},
           [tf.TensorSpec([1, 1], tf.int32, name="token_ids")])
    single("tf_lite_per_layer_embedder",
           lambda token_ids: {"embeddings": tf.reshape(tf.gather(ple_table, token_ids[0]), [1, 1, LAYERS, PLE])},
           [tf.TensorSpec([1, 1], tf.int32, name="token_ids")])

    def vision_encoder(images):
        pooled = tf.nn.avg_pool2d(images, POOL, POOL, "VALID")  # [1, 4, 4, 3]
        patches = tf.reshape(pooled, [16, 3])
        return {"features": tf.reshape(tf.tanh(tf.matmul(patches, vis_w1) + vis_b1 + vis_pos), [1, 16, DV])}

    single("tf_lite_vision_encoder", vision_encoder, [tf.TensorSpec([1, IMG, IMG, 3], tf.float32, name="images")])
    single("tf_lite_vision_adapter",
           lambda features: {"mm_embedding": tf.reshape(tf.matmul(features[0], vis_w2), [1, 16, D])},
           [tf.TensorSpec([1, 16, DV], tf.float32, name="features")])

    def audio_encoder(src_inputs, mask):
        x = src_inputs[0] * tf.cast(mask[0], tf.float32)[:, None]  # [128, 128]
        frames = tf.reshape(x, [AUDIO_TOKENS, AUDIO_FRAMES // AUDIO_TOKENS, MEL])
        feats = tf.tanh(tf.matmul(tf.reduce_mean(frames, axis=1), aud_w1) + aud_b1)  # [4, 16]
        mask_out = tf.reduce_any(tf.reshape(mask[0], [AUDIO_TOKENS, AUDIO_FRAMES // AUDIO_TOKENS]), axis=1)
        return {"features": feats[None], "mask_out": mask_out[None]}

    single("tf_lite_audio_encoder_hw", audio_encoder,
           [tf.TensorSpec([1, AUDIO_FRAMES, MEL], tf.float32, name="src_inputs"),
            tf.TensorSpec([1, AUDIO_FRAMES], tf.bool, name="mask")])

    def audio_adapter(features, mask):
        y = tf.matmul(features[0], aud_w2) * tf.cast(mask[0], tf.float32)[:, None]
        return {"mm_embedding": y[None]}

    single("tf_lite_audio_adapter", audio_adapter,
           [tf.TensorSpec([1, AUDIO_TOKENS, DA], tf.float32, name="features"),
            tf.TensorSpec([1, AUDIO_TOKENS], tf.bool, name="mask")])

    def constant_model(value):
        mod = tf.Module()
        mod.v = tf.Variable(value)
        mod.f = tf.function(lambda: {"embedding": tf.identity(mod.v)}, input_signature=[])
        return mod

    for name, value in [("tf_lite_end_of_vision", end_of_vision), ("tf_lite_end_of_audio", end_of_audio)]:
        mod = constant_model(value)
        models[name] = to_tflite(mod, {"serving_default": mod.f.get_concrete_function()}, work, name)
    return models


def metadata_textproto(sp, template):
    eot = sp.piece_to_id("<end_of_turn>")
    escaped = template.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f"""start_token {{ token_ids {{ ids: 2 }} }}
stop_tokens {{ token_ids {{ ids: 1 }} }}
stop_tokens {{ token_ids {{ ids: {eot} }} }}
stop_tokens {{ token_str: "<end_of_turn>" }}
max_num_tokens: {CTX}
llm_model_type {{
  gemma3n {{
    start_of_image_token {{ token_str: "<start_of_image>" }}
    end_of_image_token {{ token_str: "<end_of_image>" }}
    image_tensor_height: {IMG}
    image_tensor_width: {IMG}
    start_of_audio_token {{ token_str: "<start_of_audio>" }}
    end_of_audio_token {{ token_str: "<end_of_audio>" }}
  }}
}}
jinja_prompt_template: "{escaped}"
"""


def prepare_builder(root, work):
    """Copies upstream's builder into `work` with its generated flatbuffer / protobuf modules (bazel generates them)."""
    pkg = os.path.join(work, "builder")
    shutil.copytree(os.path.join(root, "python", "litert_lm_builder"), os.path.join(pkg, "litert_lm_builder"))
    subprocess.check_call([FLATC, "--python", "--gen-object-api", "--gen-onefile", "-o",
                           os.path.join(pkg, "litert_lm_builder"),
                           os.path.join(root, "schema", "core", "litertlm_header_schema.fbs")])
    with open(os.path.join(pkg, "litert_lm_builder", "litertlm_header_schema_generated.py"), encoding="utf-8") as f:
        code = f.read()
    # Bazel's flatbuffer_py_library generates object-API classes whose constructors take the fields as arguments
    # (the builder calls e.g. StringValueT(value)); released flatc versions generate argument-less constructors.
    code += """

def _accept_field_arguments(cls):
    init = cls.__init__

    def __init__(self, *args, **kwargs):
        init(self)
        for name, value in zip(list(vars(self)), args):
            setattr(self, name, value)
        for name, value in kwargs.items():
            setattr(self, name, value)

    cls.__init__ = __init__


for _cls in [c for n, c in list(globals().items()) if isinstance(c, type) and n.endswith("T")]:
    _accept_field_arguments(_cls)
"""
    with open(os.path.join(pkg, "litert_lm_builder", "litertlm_header_schema_py_generated.py"), "w",
              encoding="utf-8") as f:
        f.write(code)
    # The TFLite schema module is only used to externalize weights, which is not done here (weights stay in the
    # model graphs), so a stub satisfies the import.
    with open(os.path.join(pkg, "litert_lm_builder", "tflite_schema_py_generated.py"), "w", encoding="utf-8") as f:
        f.write("# Stub: weight externalization is not used.\n")
    protos = [os.path.join("runtime", "proto", p) for p in os.listdir(os.path.join(root, "runtime", "proto"))
              if p.endswith(".proto")]
    subprocess.check_call([PROTOC, "--python_out=" + pkg] + protos, cwd=root)
    for d in ["runtime", os.path.join("runtime", "proto")]:
        open(os.path.join(pkg, d, "__init__.py"), "a").close()
    sys.path.insert(0, pkg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("output")
    ap.add_argument("--keep", help="also copy the .tflite / tokenizer / metadata files here")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    work = tempfile.mkdtemp(prefix="mm_model_")
    try:
        tok_path, sp = train_tokenizer(work)
        models = build_models(work, sp)
        with open(os.path.join(root, GEMMA3N_TEMPLATE), encoding="utf-8") as f:
            template = f.read()
        meta = os.path.join(work, "llm_metadata.textproto")
        with open(meta, "w", encoding="utf-8") as f:
            f.write(metadata_textproto(sp, template))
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
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
