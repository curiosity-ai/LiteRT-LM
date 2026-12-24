"""Records SentencePiece's n-best / sampling encodings and extra options for the C# port's SentencePieceProcessor.

Upstream LiteRT-LM pins sentencepiece 0.2.2 (WORKSPACE, cmake/packages/sentencepiece); the reference is the
sentencepiece 0.2.2 wheel. Deterministic results are stored as is: the encode / decode extra options, NBestEncode with
its scores, SampleEncode with nbest_size 0 / 1, CalculateEntropy, BPE-dropout with alpha 1, and the scores of
SampleEncodeAndScore samples (a function of the sampled path). Sampled results cannot be reproduced: the library's
generator is an absl::BitGen, which absl salts with per-process entropy even when a seed is set; for those the wheel's
empirical distributions over many draws are stored, which the test compares with the port's.

Usage: python -I make_sentencepiece_sampling_golden.py <repo root> <output json>   (sentencepiece==0.2.2)
"""
import collections
import json
import os
import sys

import sentencepiece as spm

assert spm.__version__ == "0.2.2", spm.__version__

TEXTS = [
    "Hello world, this is a test.",
    "",
    "naïve café 日本語",
    "unbelievable",
    "<s>tokens</s> and <unk>",
    "x 火星 y",
]
ENCODE_OPTIONS = ["", "bos", "eos", "bos:eos", "reverse", "bos:eos:reverse", "reverse:bos", "unk", "eos:unk", "unk_piece:reverse"]
DECODE_OPTIONS = ["", "reverse", "bos:eos", "bos:reverse"]
NBEST_SIZES = [1, 2, 5, 10, 64]
ENTROPY_ALPHAS = [0.0, 0.1, 0.5, 1.0, 2.0]
# Short texts with few segmentations, whose sample distributions are recorded.
SAMPLE_TEXTS = ["unbelievable", "Hello world"]
NUM_DRAWS = 20000


def set_extra_options(setter, options):
  # The wheel binds SetEncodeExtraOptions / SetDecodeExtraOptions on its native processor only, and fails to convert
  # their absl::Status result to Python after the options are set.
  try:
    setter(options)
  except TypeError:
    pass


def key(ids):
  return " ".join(map(str, ids))


def distribution(draw):
  """The frequencies of the 20 most frequent encodings among NUM_DRAWS draws, and the mean number of ids."""
  draws = [draw() for _ in range(NUM_DRAWS)]
  counts = collections.Counter(key(d) for d in draws)
  return {"top": {k: v / NUM_DRAWS for k, v in counts.most_common(20)},
          "mean_length": sum(len(d) for d in draws) / NUM_DRAWS, "distinct": len(counts)}


def unigram_cases(sp):
  cases = {"encode": [], "decode": [], "nbest": [], "sample_best": [], "entropy": [], "sample_and_score": [],
           "distributions": []}
  for options in ENCODE_OPTIONS:
    set_extra_options(sp._processor.SetEncodeExtraOptions, options)
    for text in TEXTS:
      cases["encode"].append({"options": options, "text": text, "ids": sp.encode(text),
                              "pieces": sp.encode(text, out_type=str)})
      for nbest_size in [2, 5]:
        nbest = sp.nbest_encode(text, nbest_size=nbest_size, out_type="proto")
        cases["nbest"].append({"options": options, "text": text, "nbest_size": nbest_size,
                               "ids": [[p.id for p in n.pieces] for n in nbest.nbests],
                               "pieces": [[p.piece for p in n.pieces] for n in nbest.nbests],
                               "scores": [n.score for n in nbest.nbests]})
  set_extra_options(sp._processor.SetEncodeExtraOptions, "")
  for text in TEXTS:
    for nbest_size in NBEST_SIZES:
      nbest = sp.nbest_encode(text, nbest_size=nbest_size, out_type="proto")
      cases["nbest"].append({"options": "", "text": text, "nbest_size": nbest_size,
                             "ids": [[p.id for p in n.pieces] for n in nbest.nbests],
                             "pieces": [[p.piece for p in n.pieces] for n in nbest.nbests],
                             "scores": [n.score for n in nbest.nbests]})
    for nbest_size in [0, 1]:
      cases["sample_best"].append({"text": text, "nbest_size": nbest_size, "alpha": 0.5,
                                   # The Python wrapper refuses nbest_size 0 / 1 with sampling; the native
                                   # SampleEncode takes them (the best segmentation).
                                   "ids": sp._processor._EncodeAsIds(text, True, nbest_size, 0.5, False, False, False)})
    for alpha in ENTROPY_ALPHAS:
      cases["entropy"].append({"text": text, "alpha": alpha, "entropy": sp.calculate_entropy(text, alpha)})
  ids = sp.encode("Hello world, this is a test.")
  pieces = sp.encode("Hello world, this is a test.", out_type=str)
  for options in DECODE_OPTIONS:
    set_extra_options(sp._processor.SetDecodeExtraOptions, options)
    cases["decode"].append({"options": options, "ids": ids, "pieces": pieces, "text_from_ids": sp.decode(ids),
                            "text_from_pieces": sp.decode(pieces)})
  set_extra_options(sp._processor.SetDecodeExtraOptions, "")
  for text in SAMPLE_TEXTS:
    for alpha in [0.1, 0.5, 1.0]:
      samples = sp.sample_encode_and_score(text, num_samples=200, alpha=alpha, wor=False, include_best=False)
      scored = {}
      for s_ids, score in samples:
        scored[key(s_ids)] = score
      cases["sample_and_score"].append({"text": text, "alpha": alpha, "wor": False, "scores": scored})
      best = sp.sample_encode_and_score(text, num_samples=8, alpha=alpha, wor=True, include_best=True)
      cases["sample_and_score"].append({"text": text, "alpha": alpha, "wor": True, "include_best": True,
                                        "first": key(best[0][0]), "first_score": best[0][1], "count": len(best)})
      # nbest_size -1: forward-filtering backward-sampling; nbest_size 4: one of the 4 best.
      for nbest_size in [-1, 4]:
        cases["distributions"].append({"text": text, "alpha": alpha, "nbest_size": nbest_size, "draws": NUM_DRAWS,
                                       "frequencies": distribution(lambda: sp.encode(
                                           text, enable_sampling=True, nbest_size=nbest_size, alpha=alpha))})
  return cases


def bpe_cases(sp):
  cases = {"dropout_all": [], "distributions": []}
  for text in TEXTS:
    cases["dropout_all"].append({"text": text, "ids": sp.encode(text, enable_sampling=True, nbest_size=-1, alpha=1.0),
                                 "alpha0": sp.encode(text, enable_sampling=True, nbest_size=-1, alpha=0.0)})
  for text in ["unbelievable", "Hello world"]:
    for alpha in [0.1, 0.5]:
      cases["distributions"].append({"text": text, "alpha": alpha, "nbest_size": -1, "draws": NUM_DRAWS,
                                     "frequencies": distribution(lambda: sp.encode(
                                         text, enable_sampling=True, nbest_size=-1, alpha=alpha))})
  return cases


def main():
  root, out = sys.argv[1], sys.argv[2]
  testdata = os.path.join(root, "runtime", "components", "testdata")
  golden = {"version": spm.__version__,
            "unigram": unigram_cases(spm.SentencePieceProcessor(model_file=os.path.join(testdata, "sentencepiece.model"))),
            "bpe": bpe_cases(spm.SentencePieceProcessor(model_file=os.path.join(testdata, "gemma3_sentencepiece.model")))}
  with open(out, "w", encoding="utf-8") as f:
    json.dump(golden, f, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
  main()
