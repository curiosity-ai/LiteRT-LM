"""Builds the vision encoder models of vision_litert_compiled_model_executor_test.cc's GetVisionEncoderVariantsTest
(upstream builds them with a flatbuffer builder): signature i maps an input `image_input_names[i]` of
[1, num_tokens[i] * 4, 3] (or `image_dims`) to a `features` output of [1, num_tokens[i], 8].

Also the encoders / adapters of engine_vision_utils_test.cc (budgets_*).

Usage: python make_vision_signature_models.py <output dir> [model names (default: all)]
"""
import os
import sys

import numpy as np
import tensorflow as tf

MODELS = {
    "multi_sorted": (["vision_256", "vision_64", "serving_default", "vision_128"], [256, 64, 32, 128], ["images"] * 4, None),
    "multi_selection": (["vision_256", "vision_64", "vision_128"], [256, 64, 128], ["images"] * 3, None),
    "single": (["serving_default"], [16], ["pixel_values"], None),
    "non_patchified_4d": (["serving_default"], [16], ["images"], [1, 224, 224, 3]),
    "non_patchified_2d": (["serving_default"], [16], ["images"], [64, 3]),
    "multi_without_images": (["vision_64", "vision_128"], [64, 128], ["images", "pixel_values"], None),
    # engine_vision_utils_test.cc's encoders / adapters (MaybeSelectVisionSignatures).
    "budgets_gemma4": (["vision_70", "vision_280", "vision_560"], [70, 280, 560], ["images"] * 3, None),
    "budgets_lfm2": (["vision_64", "vision_256", "vision_512"], [64, 256, 512], ["images"] * 3, None),
    "budgets_qwen4": (["vision_64", "vision_256", "vision_576", "vision_1024"], [64, 256, 576, 1024], ["images"] * 4, None),
}


def build(keys, tokens, names, dims):
    module = tf.Module()
    w = tf.constant(np.ones((3, 8), np.float32))
    signatures = {}
    for key, n, name in zip(keys, tokens, names):
        shape = dims or [1, n * 4, 3]

        def f(x, n=n):
            flat = tf.reshape(x, [-1, 3])[:n]
            return {"features": tf.reshape(tf.matmul(flat, w), [1, n, 8])}

        fn = tf.function(f, input_signature=[tf.TensorSpec(shape, tf.float32, name=name)])
        setattr(module, key, fn)
        signatures[key] = fn.get_concrete_function()
    # Convert through a SavedModel to keep the signature keys.
    path = "/tmp/vision_sig_model"
    tf.saved_model.save(module, path, signatures=signatures)
    converter = tf.lite.TFLiteConverter.from_saved_model(path, signature_keys=keys)
    return converter.convert()


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    names = sys.argv[2:] or list(MODELS)
    for name in names:
        spec = MODELS[name]
        with open(os.path.join(out, f"{name}.tflite"), "wb") as f:
            f.write(build(*spec))
        print(name)


if __name__ == "__main__":
    main()
