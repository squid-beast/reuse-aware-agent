from pathlib import Path

import numpy as np
import pytest

from eval.golden_reuse import list_functions
from index.retrieve import MAX_SEQ_LENGTH, QUERY_PREFIX, EmbeddingRetriever, doc_text

TEXT_FILE = Path(__file__).parents[1] / "unit" / "fixtures" / "index" / "text.py"
QUERY = "strip and lowercase whitespace"


@pytest.mark.integration
def test_T05_real_model() -> None:
    # Imported here: CI collects this file without the embeddings group.
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    funcs = list_functions(TEXT_FILE.read_text(encoding="utf-8"), "text.py")
    retriever = EmbeddingRetriever(funcs)
    ranked = retriever.top_k(QUERY)
    assert ranked[0].name == "normalize_whitespace"
    # 0.5531393 is this pair's cosine under transformers 4.45.1 and sentence-transformers 3.2.1,
    # the stack the model was saved with: the pinned code with its transformers 5 shim matches it.
    query, doc = retriever.encoder.encode([QUERY_PREFIX + QUERY, doc_text(ranked[0])])
    cosine = query @ doc / (np.linalg.norm(query) * np.linalg.norm(doc))
    assert cosine == pytest.approx(0.5531393, abs=1e-4)
    model = retriever.encoder.model
    # The model's own query prompt is QUERY_PREFIX, and no prompt is applied by default.
    assert model.prompts["query"] == QUERY_PREFIX
    assert model.default_prompt_name is None
    assert model.max_seq_length == MAX_SEQ_LENGTH
    # The remote code loads a local folder with strict=False, so check that every tensor of the
    # pinned file reached the model unchanged.
    folder = snapshot_download(retriever.model_name, revision=retriever.revision)
    weights = load_file(Path(folder) / "model.safetensors")
    state = model[0].auto_model.state_dict()
    assert sorted(state) == sorted(weights)
    assert all(torch.equal(state[name], tensor) for name, tensor in weights.items())
