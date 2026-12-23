"""Builds the tiny multimodal (text + image + audio) Gemma 4-style and generic-model .litertlm test models that
upstream's LiteRT-LM engine runs end to end on CPU (see tests/golden/multimodal_gemma4/README.md and
tests/golden/multimodal_generic/README.md for the layouts the C# port must follow).

Like make_multimodal_test_model.py (the Gemma 3n-style model, whose helpers this script reuses): every TFLite section is
a few KB of random but fixed float32 weights converted with TensorFlow's TFLite converter, packed with upstream's
builder; the tokenizer is a small SentencePiece BPE model trained here, with the variant's special tokens.

Variants:
  gemma4   LlmMetadata gemma4 (patch 16x16, max_num_patches 144, pooling 3 -> at most 16 image tokens; Gemma 4 audio
           config, CreateDefaultGemma4Config) and the Gemma 4 E2B / E4B chat template (models/gemma4).
           tf_lite_vision_encoder: a patchified ViT-style encoder with two signatures, vision_4 (36 patches) and
             vision_16 (144 patches): images [1,P,768] f32, positions_xy [1,P,2] i32 -> features [1,P/9,16]; each
             output token is the mean of a 3x3 block of patches, found through positions_xy (padding = -1).
           tf_lite_vision_adapter: vision_adapter_4 / vision_adapter_16: features [1,T,16] -> mm_embedding [1,T,32].
           tf_lite_audio_encoder_hw: src_inputs [1,128,128], mask [1,128] bool -> features [1,32,16],
             mask_out [1,32] (4 mel frames per audio token, like Gemma 4's 40 ms tokens).
           tf_lite_audio_adapter, tf_lite_end_of_vision, tf_lite_end_of_audio.
  gemma4_merged  as gemma4 with merge_patches and skip_mel_spectrogram_extraction (the 12B layout):
           tf_lite_vision_encoder: vision_4 / vision_16 take merged patches (each 3x3 patch group is one row):
             images [1,T,6912] f32, positions_xy [1,T,2] i32 (merged-grid coordinates) -> features [1,T,16], one token
             per merged patch: tanh(patch @ W + b + pos_x[x] + pos_y[y]) (padding = -1 gives zero rows).
           tf_lite_audio_encoder_hw: src_inputs [1,32,640] (raw PCM frames of 640 samples, one audio token each),
             mask [1,32] bool -> features [1,32,16], mask_out [1,32].
  generic  LlmMetadata generic_model with images and audio enabled: custom placeholders / tokens / prefixes, fixed
           48x32 (height x width) images, a custom 64-bin log-mel config, add_image_end, no audio end.
           tf_lite_vision_encoder: images [1,48,32,3] -> features [1,6,16] (16x16 average pool); adapter -> [1,6,32].
           tf_lite_audio_encoder_hw: src_inputs [1,64,64], mask [1,64] -> features [1,8,16], mask_out [1,8].
           tf_lite_audio_adapter, tf_lite_end_of_vision (no end-of-audio model: add_audio_end is false).
  minicpmv LlmMetadata minicpmv4 (MiniCpmVDataProcessor: the image marker <image_soft_token> becomes
           <image_id>i</image_id><image>{thumbnail}</image>[<slice>{cell}</slice>...], 64 soft tokens per slice), a
           ChatML-style template, no audio.
           tf_lite_vision_encoder: the fused MiniCPM-V signature without an adapter: images [1,1088,588] f32,
             positions_xy [1,1088,2] i32, vit_positions [1,1088,2] i32 -> features [1,64,32]; token t is the mean of
             patches 17t..17t+16 of tanh(patch @ W + b + vit_x[.] + vit_y[.] + pos_x[.] + pos_y[.]) (padding = -1),
             projected to the model dimension. KV cache of 1024 entries (an image is up to 10 slices).
  lfm2     LlmMetadata lfm2 (images resized to 64x96, 16x16 patches, max_num_patches 24, pooling 2, a non-default
           normalization) with the LFM2 chat template (models/lfm2), no audio. Lfm2DataProcessor splits at <image>.
           tf_lite_vision_encoder: the single-input LFM2-VL-style encoder without an adapter: images [1,24,768] f32 ->
             features [1,6,32]; token t is the mean of tanh(patch @ W + b + pos[p]) over patches p = 4t..4t+3,
             projected to the model dimension.
  fastvlm  LlmMetadata fast_vlm (image_tensor_height 64, image_tensor_width 48; FastVlmDataProcessor splits at
           <image_soft_token>, no begin / end tokens), no audio.
           tf_lite_vision_encoder: images [1,64,48,3] -> features [1,12,16] (16x16 average pool); adapter -> [1,12,32].
  qwen4    LlmMetadata qwen4 (patch 16x16, max_num_patches 256, pooling 2 with 32x32 merged super-patches,
           temporal_patch_size 2: images and video frame pairs) with the Qwen 4 chat template (models/qwen4), no audio.
           The LLM takes a 3D mRoPE position input mrope_pos [3,T] i32 (added through T / H / W position tables);
           KV cache of 1024 entries.
           tf_lite_vision_encoder: one signature, images [1,64,3072] f32, images_t1 [1,64,3072] f32 (the second frame
             of a temporal pair), positions_xy [1,64,2] i32 -> features [1,64,32] (one token per super-patch, no
             adapter): tanh(images @ W0 + images_t1 @ W1 + b + pos_x[x] + pos_y[y]) @ W2.
  streaming LlmMetadata generic_model with audio only (the generic variant's 64-bin log-mel config, <aud> placeholders,
           <audio_start> before and an audio end after each audio) and a streaming audio encoder: 32-frame windows with
           an 8-frame overlap (feature_state_0 [1,8]), a recurrent state prev_state_0 [1,16] (an input and an output of
           the same name, swapped after every chunk) and 8 output tokens of 4 frames per window of which tokens 2..7
           (the stride's) are valid where segment_mask is set: features [1,8,16], mask [1,8] bool. KV cache 1024.
           tf_lite_audio_adapter: features, mask -> mm_embedding [1,8,32]; tf_lite_end_of_audio.
  probe_usm, probe_gemma4, probe_generic: log-mel probes for make_engine_log_mel_golden.py (see PROBE_AUDIO).
All: tf_lite_prefill_decode (prefill_8 / prefill_32 / prefill_128 / decode, KV cache of 512 entries, the inputs of
the Gemma 3n-style model), tf_lite_embedder, tf_lite_per_layer_embedder.

Usage (the TensorFlow venv of make_multimodal_test_model.py; `protoc` and `flatc` on PATH or in $PROTOC / $FLATC):
  python make_multimodal_gemma4_test_model.py <repo root> <variant> <output .litertlm> [--keep <dir>]
e.g.
  FLATC=/path/to/flatc /tmp/venv/bin/python dotnet/tools/golden/make_multimodal_gemma4_test_model.py . gemma4 \
      dotnet/tests/golden/multimodal_gemma4/multimodal_gemma4_test.litertlm
"""
import argparse
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_multimodal_test_model import CORPUS, prepare_builder, to_tflite  # noqa: E402

VOCAB = 512
D = 32
LAYERS = 2
PLE = 8
HD = 32
FF = 64
CTX = 512
PREFILL_LENGTHS = [8, 32, 128]
EMB_SCALE = 0.3
WO_SCALE = 0.5
ATTN_SCALE = 0.5
DV = 16
DA = 16

VARIANTS = {
    "gemma4": dict(
        seed=20261223,
        special=["<|turn>", "<turn|>", "<|image>", "<image|>", "<|audio>", "<audio|>", "<|image|>", "<|audio|>",
                 "<|think|>", "<|channel>", "<channel|>"],
        stop="<turn|>",
        template="models/gemma4/chat_template_e2b_e4b.jinja",
        patch=16, pool=3, signatures=[4, 16],  # output tokens per signature
        mel=128, audio_frames=128, audio_shrink=4, end_of_audio=True),
    # The Gemma 4 12B-style variant: merged 3x3 patch groups (merge_patches) and raw 640-sample PCM frames instead of
    # log-mel spectrograms (skip_mel_spectrogram_extraction).
    "gemma4_merged": dict(
        seed=20261231,
        special=["<|turn>", "<turn|>", "<|image>", "<image|>", "<|audio>", "<audio|>", "<|image|>", "<|audio|>",
                 "<|think|>", "<|channel>", "<channel|>"],
        stop="<turn|>",
        template="models/gemma4/chat_template_e2b_e4b.jinja",
        patch=16, pool=3, signatures=[4, 16], merge=True,
        mel=640, audio_frames=32, audio_shrink=1, end_of_audio=True, skip_mel=True),
    # The gemma4 variant with Gemma 4's tool call tokens (as single pieces) and its thought channel, for the LLGuidance
    # tool call constraints (tools/golden/make_constrained_decoding_golden.py).
    "gemma4_tools": dict(
        seed=20261226,
        special=["<|turn>", "<turn|>", "<|image>", "<image|>", "<|audio>", "<audio|>", "<|image|>", "<|audio|>",
                 "<|think|>", "<|channel>", "<channel|>", "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>",
                 "<|tool_response>", "<tool_response|>", '<|"|>'],
        stop="<turn|>",
        template="models/gemma4/chat_template_e2b_e4b.jinja",
        patch=16, pool=3, signatures=[4, 16],
        mel=128, audio_frames=128, audio_shrink=4, end_of_audio=True,
        channels=[("thought", "<|channel>thought\n", "<channel|>")]),
    "generic": dict(
        seed=20261224,
        special=["<|user|>", "<|assistant|>", "<|system|>", "<|end|>", "<image_start>", "<image_end>",
                 "<audio_start>", "<img>", "<aud>"],
        stop="<|end|>",
        template=None,  # GENERIC_TEMPLATE
        image_hw=(48, 32), image_pool=16,
        mel=64, audio_frames=64, audio_shrink=8, end_of_audio=False),
    "minicpmv": dict(
        seed=20261226,
        special=["<|im_start|>", "<|im_end|>", "<image_id>", "</image_id>", "<image>", "</image>", "<slice>",
                 "</slice>"],
        stop="<|im_end|>",
        template=None,  # MINICPMV_TEMPLATE
        minicpmv=dict(patches=1088, tokens=64, patch_dim=3 * 14 * 14, vit_side=70, pos_side=128),
        audio=False, end_of_vision=False, ctx=1024),
    "qwen4": dict(
        seed=20261228,
        special=["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
                 "<|video_pad|>", "<think>", "</think>", "<tool_call>", "</tool_call>"],
        stop="<|im_end|>",
        template="models/qwen4/chat_template.jinja",
        qwen4=dict(tokens=64, patch_dim=32 * 32 * 3, pos_side=64),
        audio=False, end_of_vision=False, ctx=1024, mrope=True),
    "streaming": dict(
        seed=20261229,
        special=["<|user|>", "<|assistant|>", "<|system|>", "<|end|>", "<audio_start>", "<aud>"],
        stop="<|end|>",
        template=None,  # GENERIC_TEMPLATE
        mel=64, audio_frames=32, audio_shrink=4, end_of_audio=True, streaming_audio=dict(overlap=8, skip_tokens=2),
        end_of_vision=False, ctx=1024),
    "lfm2": dict(
        seed=20261230,
        special=["<|startoftext|>", "<|im_start|>", "<|im_end|>", "<|image_start|>", "<|image_end|>", "<image>",
                 "<|tool_call_start|>", "<|tool_call_end|>", "<think>", "</think>"],
        stop="<|im_end|>",
        template="models/lfm2/chat_template.jinja",
        lfm2=dict(image_hw=(64, 96), patch=16, pool=2),
        audio=False, end_of_vision=False),
    "fastvlm": dict(
        seed=20261227,
        special=["<|im_start|>", "<|im_end|>", "<image_soft_token>"],
        stop="<|im_end|>",
        template=None,  # MINICPMV_TEMPLATE
        image_hw=(64, 48), image_pool=16,
        audio=False, end_of_vision=False),
}

# Log-mel probes (not committed; used by make_engine_log_mel_golden.py): generic models whose audio encoder / adapter
# pass the log-mel frames through unchanged (one audio token per frame, model dimension = mel bins), so that the
# engine's debugger dumps of the LLM's embeddings input hold the engine's log-mel spectrogram. Audio configs: USM
# (CreateDefaultUsmConfig), Gemma 4 (CreateDefaultGemma4Config) and the generic test model's.
PROBE_AUDIO = {
    "usm": dict(mel=128, sample_rate_hz=16000, frame_length=512, hop_length=160, fft_length=1024, input_scale=32768.0,
                pre_emphasis_factor=0.97, mel_low_hz=125.0, mel_high_hz=7500.0, mel_floor=1e-6, normalize_mel=True,
                add_floor_to_mel_before_log=False, semicausal_padding=False, non_zero_hanning=True,
                periodic_hanning=True, fft_padding_type="FFT_PADDING_TYPE_RIGHT"),
    "gemma4": dict(mel=128, sample_rate_hz=16000, frame_length=320, hop_length=160, fft_length=512, input_scale=1.0,
                   pre_emphasis_factor=0.0, mel_low_hz=0.0, mel_high_hz=8000.0, mel_floor=1e-3, normalize_mel=False,
                   add_floor_to_mel_before_log=True, semicausal_padding=True, non_zero_hanning=False,
                   periodic_hanning=True, fft_padding_type="FFT_PADDING_TYPE_CENTER"),
    "generic": dict(mel=64, sample_rate_hz=16000, frame_length=400, hop_length=160, fft_length=512, input_scale=1.0,
                    pre_emphasis_factor=0.0, mel_low_hz=60.0, mel_high_hz=7600.0, mel_floor=1e-5, normalize_mel=False,
                    add_floor_to_mel_before_log=True, semicausal_padding=False, non_zero_hanning=False,
                    periodic_hanning=True, fft_padding_type="FFT_PADDING_TYPE_CENTER"),
}
for _name, _audio in PROBE_AUDIO.items():
    VARIANTS["probe_" + _name] = dict(
        seed=20261225, special=["<aud>"], stop="<aud>", template=None, probe=_audio,
        mel=_audio["mel"], audio_frames=128, audio_shrink=1, end_of_audio=False)

# The probes' template: the audio placeholders, then ".".
PROBE_TEMPLATE = """{%- for message in messages -%}{%- for item in message['content'] -%}
{%- if item['type'] == 'audio' -%}<aud>{%- endif -%}{%- endfor -%}{%- endfor -%}."""

# A small chat template for the generic model: <img> / <aud> placeholders for the media items.
GENERIC_TEMPLATE = """{%- for message in messages -%}
<|{{ message['role'] }}|>
{%- if message['content'] is string -%}{{ message['content'] }}
{%- else -%}{%- for item in message['content'] -%}
{%- if item['type'] == 'text' -%}{{ item['text'] }}
{%- elif item['type'] == 'image' -%}<img>
{%- elif item['type'] == 'audio' -%}<aud>
{%- endif -%}{%- endfor -%}{%- endif -%}<|end|>
{% endfor -%}
{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}"""


# A ChatML-style template for the MiniCPM-V and FastVLM models: images render as <image_soft_token>.
MINICPMV_TEMPLATE = """{%- for message in messages -%}
<|im_start|>{{ message['role'] }}
{% if message['content'] is string -%}{{ message['content'] }}
{%- else -%}{%- for item in message['content'] -%}
{%- if item['type'] == 'text' -%}{{ item['text'] }}
{%- elif item['type'] == 'image' -%}<image_soft_token>
{%- endif -%}{%- endfor -%}{%- endif -%}<|im_end|>
{% endfor -%}
{%- if add_generation_prompt -%}<|im_start|>assistant
{% endif -%}"""


def train_tokenizer(work, special):
    import sentencepiece as spm

    corpus = os.path.join(work, "corpus.txt")
    with open(corpus, "w", encoding="utf-8") as f:
        for _ in range(20):
            f.write(CORPUS)
    prefix = os.path.join(work, "tok")
    spm.SentencePieceTrainer.train(
        input=corpus, model_prefix=prefix, model_type="bpe", vocab_size=VOCAB, character_coverage=1.0,
        byte_fallback=True, pad_id=0, eos_id=1, bos_id=2, unk_id=3, pad_piece="<pad>", eos_piece="<eos>",
        bos_piece="<bos>", unk_piece="<unk>", user_defined_symbols=special, split_digits=True,
        num_threads=1, hard_vocab_limit=True, add_dummy_prefix=False, remove_extra_whitespaces=False,
        normalization_rule_name="identity", minloglevel=2)
    sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
    assert sp.vocab_size() == VOCAB, sp.vocab_size()
    return prefix + ".model", sp


def build_models(work, sp, v):
    import tensorflow as tf

    rng = np.random.default_rng(v["seed"])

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
                           w1=w(D, FF), w2=w(FF, D)))
    w_out = w(D, VOCAB, scale=1.0)
    bias = np.zeros(VOCAB, np.float32)
    for i in range(VOCAB):
        if sp.is_control(i) or sp.is_unknown(i) or sp.is_byte(i) or sp.id_to_piece(i) in v["special"]:
            bias[i] = -30.0
    b_out = tf.constant(bias)
    end_of_vision = w(1, 1, D, scale=1.0)
    end_of_audio = w(1, 1, D, scale=1.0)

    def rms_norm(x, g):
        return x * tf.math.rsqrt(tf.reduce_mean(x * x, axis=-1, keepdims=True) + 1e-6) * g

    mrope_tables = [w(CTX, D, scale=0.5) for _ in range(3)] if v.get("mrope") else None

    def llm(embeddings, ple, input_pos, mask, kv, logits, mrope_pos=None):
        t = embeddings.shape[1]
        h = embeddings[0] + tf.gather(pos_table, input_pos)
        if mrope_pos is not None:  # 3D (T, H, W) RoPE positions, through one table per axis
            for axis in range(3):
                h = h + tf.gather(mrope_tables[axis], tf.minimum(tf.maximum(mrope_pos[axis], 0), CTX - 1))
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
        return out

    def llm_fn(t, logits):
        specs = [tf.TensorSpec([1, t, D], tf.float32, name="embeddings"),
                 tf.TensorSpec([1, t, LAYERS, PLE], tf.float32, name="per_layer_embeddings"),
                 tf.TensorSpec([t], tf.int32, name="input_pos"),
                 tf.TensorSpec([1, 1, t, CTX], tf.float32, name="mask")]
        names = [f"kv_cache_{c}_{i}" for i in range(LAYERS) for c in "kv"]
        specs += [tf.TensorSpec([1, 1, CTX, HD], tf.float32, name=n) for n in names]
        mrope = ""
        if v.get("mrope"):
            specs.append(tf.TensorSpec([3, t], tf.int32, name="mrope_pos"))
            mrope = "mrope_pos"
        src = (f"def f(embeddings, per_layer_embeddings, input_pos, mask, {', '.join(names)}{', ' + mrope if mrope else ''}):\n"
               f"    return llm(embeddings, per_layer_embeddings, input_pos, mask, "
               f"{{{', '.join(f'{n!r}: {n}' for n in names)}}}, logits{', mrope_pos=mrope_pos' if mrope else ''})\n")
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

    if v.get("probe"):
        pass
    elif "qwen4" in v:
        c = v["qwen4"]
        n_t, pd = c["tokens"], c["patch_dim"]
        vis_w0 = w(pd, DV, scale=2.0 / np.sqrt(pd))
        vis_w1 = w(pd, DV, scale=2.0 / np.sqrt(pd))
        vis_b = w(DV, scale=0.5)
        pos_x, pos_y = w(c["pos_side"], DV, scale=0.5), w(c["pos_side"], DV, scale=0.5)
        vis_w2 = w(DV, D, scale=1.0)

        def qwen_vit(images, images_t1, positions_xy):
            pos = positions_xy[0]
            x = tf.minimum(tf.maximum(pos[:, 0], 0), c["pos_side"] - 1)
            y = tf.minimum(tf.maximum(pos[:, 1], 0), c["pos_side"] - 1)
            feats = tf.tanh(tf.matmul(images[0], vis_w0) + tf.matmul(images_t1[0], vis_w1) + vis_b
                            + tf.gather(pos_x, x) + tf.gather(pos_y, y))
            return {"features": tf.matmul(feats, vis_w2)[None]}

        single("tf_lite_vision_encoder", qwen_vit,
               [tf.TensorSpec([1, n_t, pd], tf.float32, name="images"),
                tf.TensorSpec([1, n_t, pd], tf.float32, name="images_t1"),
                tf.TensorSpec([1, n_t, 2], tf.int32, name="positions_xy")])
    elif "lfm2" in v:
        c = v["lfm2"]
        h, wd = c["image_hw"]
        n_p = (h // c["patch"]) * (wd // c["patch"])
        n_t = n_p // (c["pool"] * c["pool"])
        pd = c["patch"] * c["patch"] * 3
        vis_w1 = w(pd, DV, scale=2.0 / np.sqrt(pd))
        vis_b1 = w(DV, scale=0.5)
        vis_pos = w(n_p, DV, scale=0.5)
        vis_w2 = w(DV, D, scale=1.0)
        group = tf.constant(np.repeat(np.arange(n_t), n_p // n_t).astype(np.int32))

        def lfm2_encoder(images):
            feats = tf.tanh(tf.matmul(images[0], vis_w1) + vis_b1 + vis_pos)
            onehot = tf.one_hot(group, n_t, dtype=tf.float32)  # [P, T]
            pooled = tf.matmul(onehot, feats, transpose_a=True) * (n_t / n_p)
            return {"features": tf.matmul(pooled, vis_w2)[None]}

        single("tf_lite_vision_encoder", lfm2_encoder, [tf.TensorSpec([1, n_p, pd], tf.float32, name="images")])
    elif "minicpmv" in v:
        # Fused navit + resampler stand-in: per patch tanh(patch @ W + b + vit_x + vit_y + pos_x + pos_y), the mean of
        # each run of patches / tokens patches (padded patches, position -1, add nothing), projected to D.
        c = v["minicpmv"]
        n_p, n_t, pd, shrink = c["patches"], c["tokens"], c["patch_dim"], c["patches"] // c["tokens"]
        vis_w1 = w(pd, DV, scale=2.0 / np.sqrt(pd))
        vis_b1 = w(DV, scale=0.5)
        vit_x, vit_y = w(c["vit_side"], DV, scale=0.5), w(c["vit_side"], DV, scale=0.5)
        pos_x, pos_y = w(c["pos_side"], DV, scale=0.5), w(c["pos_side"], DV, scale=0.5)
        vis_w2 = w(DV, D, scale=1.0)
        group = tf.constant(np.repeat(np.arange(n_t), shrink).astype(np.int32))

        def fused(images, positions_xy, vit_positions):
            pos, vit = positions_xy[0], vit_positions[0]
            valid = tf.cast(vit[:, 0] >= 0, tf.float32)
            px = tf.minimum(tf.maximum(pos[:, 0], 0), c["pos_side"] - 1)
            py = tf.minimum(tf.maximum(pos[:, 1], 0), c["pos_side"] - 1)
            vx, vy = tf.maximum(vit[:, 0], 0), tf.maximum(vit[:, 1], 0)
            feats = tf.tanh(tf.matmul(images[0], vis_w1) + vis_b1 + tf.gather(vit_x, vx) + tf.gather(vit_y, vy)
                            + tf.gather(pos_x, px) + tf.gather(pos_y, py))
            onehot = tf.one_hot(group, n_t, dtype=tf.float32) * valid[:, None]  # [P, T]
            pooled = tf.matmul(onehot, feats, transpose_a=True) * (1.0 / shrink)
            return {"features": tf.matmul(pooled, vis_w2)[None]}

        single("tf_lite_vision_encoder", fused,
               [tf.TensorSpec([1, n_p, pd], tf.float32, name="images"),
                tf.TensorSpec([1, n_p, 2], tf.int32, name="positions_xy"),
                tf.TensorSpec([1, n_p, 2], tf.int32, name="vit_positions")])
    elif "signatures" not in v and "image_hw" not in v:
        pass  # no vision sections
    elif "signatures" in v and v.get("merge"):
        # Merged patches: each row is a pool x pool group of patches, one output token per row.
        pool = v["pool"]
        patch_dim = v["patch"] * v["patch"] * 3 * pool * pool
        vis_w1 = w(patch_dim, DV, scale=2.0 / np.sqrt(patch_dim))
        vis_b1 = w(DV, scale=0.5)
        max_side = max(v["signatures"])  # a merged grid side can be at most this many merged patches
        pos_x = w(max_side, DV, scale=0.5)
        pos_y = w(max_side, DV, scale=0.5)
        vis_w2 = w(DV, D, scale=1.0)

        def merged_vit(tokens):
            def f(images, positions_xy):
                pos = positions_xy[0]  # [T, 2]
                x, y = pos[:, 0], pos[:, 1]
                valid = tf.cast(x >= 0, tf.float32)[:, None]
                xc, yc = tf.maximum(x, 0), tf.maximum(y, 0)
                feats = tf.tanh(tf.matmul(images[0], vis_w1) + vis_b1 + tf.gather(pos_x, xc) + tf.gather(pos_y, yc))
                return {"features": (feats * valid)[None]}

            return tf.function(f, input_signature=[tf.TensorSpec([1, tokens, patch_dim], tf.float32, name="images"),
                                                   tf.TensorSpec([1, tokens, 2], tf.int32, name="positions_xy")])

        enc, adp = tf.Module(), tf.Module()
        enc_sigs, adp_sigs = {}, {}
        for tokens in v["signatures"]:
            fn = merged_vit(tokens)
            setattr(enc, f"vision_{tokens}", fn)
            enc_sigs[f"vision_{tokens}"] = fn.get_concrete_function()
            afn = tf.function(lambda features: {"mm_embedding": tf.matmul(features, vis_w2)},
                              input_signature=[tf.TensorSpec([1, tokens, DV], tf.float32, name="features")])
            setattr(adp, f"vision_adapter_{tokens}", afn)
            adp_sigs[f"vision_adapter_{tokens}"] = afn.get_concrete_function()
        models["tf_lite_vision_encoder"] = to_tflite(enc, enc_sigs, work, "vision_encoder")
        models["tf_lite_vision_adapter"] = to_tflite(adp, adp_sigs, work, "vision_adapter")
    elif "signatures" in v:
        # Patchified ViT-style encoder: per patch tanh(patch @ W + b + pos_x[x] + pos_y[y]), then the mean of each
        # pool x pool block of patches (row-major over the pooled grid, whose width comes from the largest x).
        pool = v["pool"]
        patch_dim = v["patch"] * v["patch"] * 3
        vis_w1 = w(patch_dim, DV, scale=2.0 / np.sqrt(patch_dim))
        vis_b1 = w(DV, scale=0.5)
        max_side = max(v["signatures"]) * pool * pool  # a grid side can be at most this many patches
        pos_x = w(max_side, DV, scale=0.5)
        pos_y = w(max_side, DV, scale=0.5)
        vis_w2 = w(DV, D, scale=1.0)

        def vit(tokens):
            p = tokens * pool * pool

            def f(images, positions_xy):
                pos = positions_xy[0]  # [P, 2]
                x, y = pos[:, 0], pos[:, 1]
                valid = x >= 0
                xc, yc = tf.maximum(x, 0), tf.maximum(y, 0)
                width = (tf.reduce_max(x) + 1) // pool
                token = (yc // pool) * width + xc // pool
                onehot = tf.one_hot(token, tokens, dtype=tf.float32) * tf.cast(valid, tf.float32)[:, None]  # [P, T]
                feats = tf.tanh(tf.matmul(images[0], vis_w1) + vis_b1 + tf.gather(pos_x, xc) + tf.gather(pos_y, yc))
                return {"features": (tf.matmul(onehot, feats, transpose_a=True) * (1.0 / (pool * pool)))[None]}

            return tf.function(f, input_signature=[tf.TensorSpec([1, p, patch_dim], tf.float32, name="images"),
                                                   tf.TensorSpec([1, p, 2], tf.int32, name="positions_xy")])

        enc, adp = tf.Module(), tf.Module()
        enc_sigs, adp_sigs = {}, {}
        for tokens in v["signatures"]:
            fn = vit(tokens)
            setattr(enc, f"vision_{tokens}", fn)
            enc_sigs[f"vision_{tokens}"] = fn.get_concrete_function()
            afn = tf.function(lambda features: {"mm_embedding": tf.matmul(features, vis_w2)},
                              input_signature=[tf.TensorSpec([1, tokens, DV], tf.float32, name="features")])
            setattr(adp, f"vision_adapter_{tokens}", afn)
            adp_sigs[f"vision_adapter_{tokens}"] = afn.get_concrete_function()
        models["tf_lite_vision_encoder"] = to_tflite(enc, enc_sigs, work, "vision_encoder")
        models["tf_lite_vision_adapter"] = to_tflite(adp, adp_sigs, work, "vision_adapter")
    else:
        h, wd = v["image_hw"]
        pool = v["image_pool"]
        n = (h // pool) * (wd // pool)
        vis_w1 = w(3, DV, scale=2.0)
        vis_b1 = w(DV, scale=0.5)
        vis_pos = w(n, DV, scale=0.5)
        vis_w2 = w(DV, D, scale=1.0)

        def vision_encoder(images):
            pooled = tf.nn.avg_pool2d(images, pool, pool, "VALID")
            patches = tf.reshape(pooled, [n, 3])
            return {"features": tf.reshape(tf.tanh(tf.matmul(patches, vis_w1) + vis_b1 + vis_pos), [1, n, DV])}

        single("tf_lite_vision_encoder", vision_encoder, [tf.TensorSpec([1, h, wd, 3], tf.float32, name="images")])
        single("tf_lite_vision_adapter",
               lambda features: {"mm_embedding": tf.reshape(tf.matmul(features[0], vis_w2), [1, n, D])},
               [tf.TensorSpec([1, n, DV], tf.float32, name="features")])

    if not v.get("audio", True):
        return models
    mel, frames, shrink = v["mel"], v["audio_frames"], v["audio_shrink"]
    tokens = frames // shrink
    aud_w1 = w(mel, DA, scale=(4.0 / np.sqrt(mel)) if v.get("skip_mel") else 0.3)
    aud_b1 = w(DA, scale=0.5)
    aud_w2 = w(DA, D, scale=1.0)

    if v.get("streaming_audio"):
        sa = v["streaming_audio"]
        aud_u = w(DA, DA, scale=0.5)
        aud_v = w(DA, DA, scale=0.5)

        def streaming_encoder(src_inputs, segment_mask, prev_state_0, feature_state_0):
            m = tf.cast(segment_mask[0], tf.float32)
            x = src_inputs[0] * m[:, None]
            grouped = tf.reduce_mean(tf.reshape(x, [tokens, shrink, mel]), axis=1)  # [T, mel]
            valid = tf.logical_and(tf.reshape(segment_mask[0], [tokens, shrink])[:, 0], tf.range(tokens) >= sa["skip_tokens"])
            vf = tf.cast(valid, tf.float32)
            feats = tf.tanh(tf.matmul(grouped, aud_w1) + aud_b1 + tf.matmul(prev_state_0, aud_u)) * vf[:, None]
            count = tf.maximum(tf.reduce_sum(vf), 1.0)
            new_state = tf.tanh(tf.matmul(tf.reduce_sum(feats, axis=0, keepdims=True) / count, aud_v) + prev_state_0 * 0.5)
            return {"features": feats[None], "mask": valid[None], "prev_state_0": new_state,
                    "feature_state_0": feature_state_0 + 1.0}

        single("tf_lite_audio_encoder_hw", streaming_encoder,
               [tf.TensorSpec([1, frames, mel], tf.float32, name="src_inputs"),
                tf.TensorSpec([1, frames], tf.bool, name="segment_mask"),
                tf.TensorSpec([1, DA], tf.float32, name="prev_state_0"),
                tf.TensorSpec([1, sa["overlap"]], tf.float32, name="feature_state_0")])

    def audio_encoder(src_inputs, mask):
        x = src_inputs[0] * tf.cast(mask[0], tf.float32)[:, None]
        grouped = tf.reshape(x, [tokens, shrink, mel])
        mask_out = tf.reduce_any(tf.reshape(mask[0], [tokens, shrink]), axis=1)
        if v.get("probe"):  # the frames themselves
            return {"features": grouped[:, 0][None], "mask_out": mask_out[None]}
        feats = tf.tanh(tf.matmul(tf.reduce_mean(grouped, axis=1), aud_w1) + aud_b1)
        return {"features": feats[None], "mask_out": mask_out[None]}

    if not v.get("streaming_audio"):
        single("tf_lite_audio_encoder_hw", audio_encoder,
               [tf.TensorSpec([1, frames, mel], tf.float32, name="src_inputs"),
                tf.TensorSpec([1, frames], tf.bool, name="mask")])

    def audio_adapter(features, mask):
        if v.get("probe"):
            return {"mm_embedding": features * tf.cast(mask, tf.float32)[:, :, None]}
        y = tf.matmul(features[0], aud_w2) * tf.cast(mask[0], tf.float32)[:, None]
        return {"mm_embedding": y[None]}

    single("tf_lite_audio_adapter", audio_adapter,
           [tf.TensorSpec([1, tokens, DA], tf.float32, name="features"),
            tf.TensorSpec([1, tokens], tf.bool, name="mask")])

    def constant_model(value):
        mod = tf.Module()
        mod.v = tf.Variable(value)
        mod.f = tf.function(lambda: {"embedding": tf.identity(mod.v)}, input_signature=[])
        return mod

    ends = [] if v.get("probe") or v.get("end_of_vision") is False else [("tf_lite_end_of_vision", end_of_vision)]
    if v["end_of_audio"]:
        ends.append(("tf_lite_end_of_audio", end_of_audio))
    for name, value in ends:
        mod = constant_model(value)
        models[name] = to_tflite(mod, {"serving_default": mod.f.get_concrete_function()}, work, name)
    return models


# Test images of the minicpmv set (written next to the model): sizes that give a thumbnail plus a 2x1 grid (one row), a
# 1x2 grid (two rows, joined by a newline) and a 3x1 grid.
MINICPMV_IMAGES = {"minicpmv_600x500.png": (600, 500), "minicpmv_400x900.png": (400, 900),
                   "minicpmv_1400x500.png": (1400, 500)}


def write_minicpmv_images(directory):
    from PIL import Image

    for name, (wd, h) in MINICPMV_IMAGES.items():
        y, x = np.mgrid[0:h, 0:wd]
        rgb = np.stack([(7 * x + 3 * y) % 256, (11 * y) % 256, (x * y // 64) % 256], axis=-1).astype(np.uint8)
        Image.fromarray(rgb, "RGB").save(os.path.join(directory, name), optimize=True)


def escape(s):
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def metadata_textproto(sp, variant, template):
    v = VARIANTS[variant]
    stop = sp.piece_to_id(v["stop"])
    head = f"""start_token {{ token_ids {{ ids: 2 }} }}
stop_tokens {{ token_ids {{ ids: 1 }} }}
stop_tokens {{ token_ids {{ ids: {stop} }} }}
stop_tokens {{ token_str: "{v['stop']}" }}
max_num_tokens: {CTX}
"""
    if variant == "qwen4":
        model_type = """llm_model_type {
  qwen4 {
    patch_width: 16
    patch_height: 16
    max_num_patches: 256
    pooling_kernel_size: 2
    temporal_patch_size: 2
  }
}
"""
    elif variant == "minicpmv":
        model_type = "llm_model_type { minicpmv4 {} }\n"
    elif variant == "lfm2":
        c = v["lfm2"]
        h, wd = c["image_hw"]
        model_type = f"""llm_model_type {{
  lfm2 {{
    start_of_image_token {{ token_str: "<|image_start|>" }}
    end_of_image_token {{ token_str: "<|image_end|>" }}
    patch_width: {c['patch']}
    patch_height: {c['patch']}
    max_num_patches: {(h // c['patch']) * (wd // c['patch'])}
    pooling_kernel_size: {c['pool']}
    image_tensor_height: {h}
    image_tensor_width: {wd}
    normalization_mean: [0.5, 0.4, 0.3]
    normalization_std: [0.25, 0.5, 0.75]
    normalization_rescale_factor: 0.00390625
  }}
}}
"""
    elif variant == "fastvlm":
        h, wd = v["image_hw"]
        model_type = f"llm_model_type {{ fast_vlm {{ image_tensor_height: {h} image_tensor_width: {wd} }} }}\n"
    elif variant in ("gemma4", "gemma4_merged", "gemma4_tools"):
        extra = "    merge_patches: true\n    skip_mel_spectrogram_extraction: true\n" if variant == "gemma4_merged" else ""
        model_type = f"""llm_model_type {{
  gemma4 {{
    start_of_image_token {{ token_str: "<|image>" }}
    end_of_image_token {{ token_str: "<image|>" }}
    patch_width: 16
    patch_height: 16
    max_num_patches: 144
    start_of_audio_token {{ token_str: "<|audio>" }}
    end_of_audio_token {{ token_str: "<audio|>" }}
{extra}  }}
}}
"""
    elif variant == "streaming":
        model_type = f"""llm_model_type {{
  generic_model {{
    audio_enabled: true
    delimiter_regex: "(<aud>)"
    audio_token_regex: "<aud>"
    audio_sample_rate_hz: 16000
    audio_num_channels: 1
    audio_frame_length: 400
    audio_hop_length: 160
    audio_fft_length: 512
    audio_input_scale: 1.0
    audio_pre_emphasis_factor: 0.0
    audio_num_mel_bins: {v['mel']}
    audio_mel_low_hz: 60.0
    audio_mel_high_hz: 7600.0
    audio_mel_floor: 1e-5
    audio_normalize_mel: false
    audio_add_floor_to_mel_before_log: true
    audio_semicausal_padding: false
    audio_non_zero_hanning: false
    audio_periodic_hanning: true
    audio_fft_padding_type: FFT_PADDING_TYPE_CENTER
    start_of_audio_token {{ token_str: "<audio_start>" }}
    add_audio_end: true
  }}
}}
"""
    elif v.get("probe"):
        a = v["probe"]
        fields = "\n".join(f"    audio_{k}: {str(x).lower() if isinstance(x, bool) else x}"
                           for k, x in a.items() if k != "mel")
        model_type = f"""llm_model_type {{
  generic_model {{
    audio_enabled: true
    delimiter_regex: "(<aud>)"
    audio_token_regex: "<aud>"
    audio_num_channels: 1
    audio_num_mel_bins: {a['mel']}
{fields}
    add_audio_end: false
  }}
}}
"""
    else:
        h, wd = v["image_hw"]
        model_type = f"""llm_model_type {{
  generic_model {{
    image_enabled: true
    audio_enabled: true
    delimiter_regex: "(<img>|<aud>)"
    image_token_regex: "<img>"
    audio_token_regex: "<aud>"
    image_tensor_height: {h}
    image_tensor_width: {wd}
    start_of_image_token {{ token_str: "<image_start>" }}
    end_of_image_token {{ token_str: "<image_end>" }}
    image_prefix: "\\n"
    image_suffix: "\\n"
    add_image_end: true
    audio_sample_rate_hz: 16000
    audio_num_channels: 1
    audio_frame_length: 400
    audio_hop_length: 160
    audio_fft_length: 512
    audio_input_scale: 1.0
    audio_pre_emphasis_factor: 0.0
    audio_num_mel_bins: {v['mel']}
    audio_mel_low_hz: 60.0
    audio_mel_high_hz: 7600.0
    audio_mel_floor: 1e-5
    audio_normalize_mel: false
    audio_add_floor_to_mel_before_log: true
    audio_semicausal_padding: false
    audio_non_zero_hanning: false
    audio_periodic_hanning: true
    audio_fft_padding_type: FFT_PADDING_TYPE_CENTER
    start_of_audio_token {{ token_str: "<audio_start>" }}
    audio_prefix: " "
    add_audio_end: false
  }}
}}
"""
    channels = "".join(f'channels {{ channel_name: "{n}" start: "{escape(a)}" end: "{escape(e)}" }}\n'
                       for n, a, e in v.get("channels", []))
    return head + model_type + channels + f'jinja_prompt_template: "{escape(template)}"\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("variant", choices=sorted(VARIANTS))
    ap.add_argument("output")
    ap.add_argument("--keep", help="also copy the .tflite / tokenizer / metadata files here")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    v = VARIANTS[args.variant]
    work = tempfile.mkdtemp(prefix="mm4_model_")
    try:
        if v.get("probe"):
            # One token per log-mel frame of up to 10 s of audio; the model dimension is the number of mel bins.
            globals().update(D=v["mel"], DA=v["mel"], CTX=1024)
        if v.get("ctx"):
            globals().update(CTX=v["ctx"])
        tok_path, sp = train_tokenizer(work, v["special"])
        models = build_models(work, sp, v)
        if v["template"]:
            with open(os.path.join(root, v["template"]), encoding="utf-8") as f:
                template = f.read()
        else:
            template = (PROBE_TEMPLATE if v.get("probe") else
                        MINICPMV_TEMPLATE if args.variant in ("minicpmv", "fastvlm") else GENERIC_TEMPLATE)
        meta = os.path.join(work, "llm_metadata.textproto")
        with open(meta, "w", encoding="utf-8") as f:
            f.write(metadata_textproto(sp, args.variant, template))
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
        if args.variant == "minicpmv":
            write_minicpmv_images(os.path.dirname(os.path.abspath(args.output)))
        print(f"{args.output}: {os.path.getsize(args.output)} bytes")
        for model_type, path in models.items():
            print(f"  {model_type}: {os.path.getsize(path)} bytes")
        for i in range(4, 4 + len(v["special"])):
            print(f"  id {i}: {sp.id_to_piece(i)}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
