"""Session construction and tokenizer loading.

The heavy imports stay inside the functions: the server imports this module
along with the rest of ``app.encoders``, and must not load them on startup.
"""

from __future__ import annotations

import os


def create_session(path):
    import onnxruntime

    from app.encoders import store

    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.intra_op_num_threads = store.THREADS
    return onnxruntime.InferenceSession(
        os.fspath(path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def load_tokenizer(path, max_seq_length: int):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(os.fspath(path))
    tokenizer.enable_truncation(max_length=int(max_seq_length))
    return tokenizer
