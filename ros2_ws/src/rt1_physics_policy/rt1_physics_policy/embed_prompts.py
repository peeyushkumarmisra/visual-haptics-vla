# ==================================================================================================
# embed_prompts.py   
# --------------------------------------------------------------------------------------------------
# Target:
#   Compute the MiniLM sentence embedding of every prompt ONCE on CPU and cache
#   it, so neither training nor the live node runs a language model.
#
# Physics / Math Implemented:
#   - e = all-MiniLM-L6-v2(text), L2-normalised, 384-d.
#   - Prints the cosine-similarity matrix: P_STIFF_0 and P_STIFF_1 differ by one
#     word, so they sit very close; FiLM has to amplify that small difference.
#
# Inputs & Outputs:
#   In : config.PROMPT_TEXTS, checked against every schedule JSON
#   Out: /workspace/data/prompt_embeddings.npz {ids, texts, embeddings (N, 384)}
# Run :  python3 -m rt1_physics_policy.embed_prompts
# ==================================================================================================

import json
import argparse
import numpy as np
from pathlib import Path
from rt1_physics_policy.config import DATA_ROOT, EMBED_PATH, PROMPT_TEXTS

def check_schedules(schedule_dir):
    """Every prompt text actually spawned must equal the text we embed."""
    for schedule_path in sorted(Path(schedule_dir).glob("*.json")):
        for ep in json.loads(schedule_path.read_text()) ["episodes"]:
            expected = PROMPT_TEXTS.get(ep["prompt_id"])
            if expected != ep['prompt_text']:
                raise SystemExit(
                    f"{schedule_path.name}: {ep['prompt_id']} text "
                    f"'{ep["prompt_id"]}' != config '{expected}'"
                )

def load_embeddings(path=EMBED_PATH, whiten=True):
    """{prompt_id: (384,) float32}. whiten=True: centre the prompt set and give every
    principal axis equal variance, then unit-normalise. Prompts that differ by one word
    (raw cosine 0.96) become as distinct as any pair (cosine -1/3 for 4 prompts).
    Used by training AND the live node, so both always see the same vectors."""
    data = np.load(path)
    ids = [str(i) for i in data["ids"]]
    vectors = data["embeddings"].astype(np.float64)
    if whiten:
        centred = vectors - vectors.mean(axis=0)
        u, s, vt = np.linalg.svd(centred, full_matrices=False)
        keep = s > 1e-6 * s[0]
        vectors = (u[:, keep] * np.sqrt(len(ids) - 1)) @ vt[keep]
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return {i: v.astype(np.float32) for i, v in zip(ids, vectors)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--schedules", default=str(DATA_ROOT / "schedules"))
    parser.add_argument("--out", default=str(EMBED_PATH))
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()
    check_schedules(args.schedules)
    from sentence_transformers import SentenceTransformer
    ids = list(PROMPT_TEXTS)
    texts = [PROMPT_TEXTS[i] for i in ids]
    embeddings = SentenceTransformer(args.model, device="cpu").encode(
        texts, normalize_embeddings=True).astype(np.float32)
    np.savez(args.out, ids=np.array(ids), text=np.array(texts), embeddings=embeddings)
    print(f'Saved {embeddings.shape} to {args.out}\n Cosine Similarity:')
    similarity = embeddings @ embeddings.T
    header = " " * 10
    for i  in ids:
        formatted_id = f"{i:>11s}"
        header += formatted_id
    print(header)
    for i, row in zip(ids, similarity):
        formatted_row_id = f"{i:>10s}"
        formatted_values = ""
        for v in row:
            formatted_values += f"{v:11.4f}"
        print(formatted_row_id + formatted_values)

if __name__ == "__main__":
    main()