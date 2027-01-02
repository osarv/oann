# The reference speech/kokoro.olang's test is held to: onnxruntime on the published export, uncommitted use only.
#   python3 -I speech/tools/kokoro_reference.py MODEL_DIR OUT.f32
# MODEL_DIR holds model.onnx, tokenizer.json and af_heart.bin (onnx-community/Kokoro-82M-v1.0-ONNX).
import json
import sys

import numpy as np
import onnxruntime as ort

TEXT = "ðə wˈɛðəɹ tədˈA ɪz mˈOstli sˈʌni, wɪð ə hˈI ʌv twˈɛlv dᵊɡɹˈiz."

d, out = sys.argv[1] + "/", sys.argv[2]
vocab = json.load(open(d + "tokenizer.json"))["model"]["vocab"]
ids = [vocab[c] for c in TEXT if c in vocab]
voice = np.fromfile(d + "af_heart.bin", dtype=np.float32).reshape(-1, 1, 256)
session = ort.InferenceSession(d + "model.onnx")
feed = {"input_ids": np.array([[0] + ids + [0]], np.int64), "style": voice[len(ids)],
        "speed": np.array([1.0], np.float32)}
session.run(None, feed)[0].ravel().astype(np.float32).tofile(out)
