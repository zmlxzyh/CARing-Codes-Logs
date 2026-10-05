"""Train the EHR RQ-VAE and turn disease embeddings into three-token SIDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from rq.models.rqvae import RQVAE


DATA_DIR = Path("data/EHR/mimic3_icd_name_path")
EMBEDDINGS = Path("embeddings/mimic3_icd.emb-qwen3-embedding-8b.npy")
TEXT_ROWS = Path("embeddings/mimic3_icd.embedding_texts.jsonl")
CHECKPOINT = Path("rq/checkpoints/seed_2024/best_loss_model.pth")
SID_INDEX = Path("index/mimic3_icd.index.json")
SEED = 2024
EPOCHS = 10000
EVAL_EVERY = 50
BATCH_SIZE = 8192
LEARNING_RATE = 1e-3
WARMUP_EPOCHS = 50
REPAIR_EPSILON = 0.003
REPAIR_ROUNDS = 20

MODEL_CONFIG = {
    "in_dim": 4096,
    "num_emb_list": [256, 256, 256],
    "e_dim": 32,
    "layers": [2048, 1024, 512, 256, 128, 64],
    "dropout_prob": 0.0,
    "bn": False,
    "loss_type": "mse",
    "quant_loss_weight": 1.0,
    "beta": 0.25,
    "kmeans_init": True,
    "kmeans_iters": 100,
    "sk_epsilons": [0.003, 0.003, 0.003],
    "sk_iters": 50,
}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_embeddings(data_dir: Path) -> np.ndarray:
    embeddings = np.load(data_dir / EMBEDDINGS, allow_pickle=False)
    if embeddings.ndim != 2 or embeddings.shape[1] != 4096:
        raise ValueError("expected an N x 4096 disease embedding matrix")
    return embeddings.astype(np.float32, copy=False)


def load_disease_ids(data_dir: Path, count: int) -> list[str]:
    with (data_dir / TEXT_ROWS).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    disease_ids = [row["disease_id"] for row in rows]
    if len(rows) != count or [row["row_index"] for row in rows] != list(range(count)):
        raise ValueError("embedding rows and disease mapping have different orders")
    if disease_ids != sorted(set(disease_ids)):
        raise ValueError("disease IDs must be unique and sorted")
    return disease_ids


def batches(embeddings: np.ndarray, batch_size: int, device: str):
    for start in range(0, len(embeddings), batch_size):
        yield torch.from_numpy(embeddings[start : start + batch_size]).to(device)


@torch.inference_mode()
def evaluate(model: RQVAE, embeddings: np.ndarray, device: str) -> tuple[float, np.ndarray]:
    model.eval()
    losses, assignments = [], []
    for batch in batches(embeddings, BATCH_SIZE, device):
        output, quant_loss, indices = model(batch, use_sk=False)
        loss, _ = model.compute_loss(output, quant_loss, xs=batch)
        losses.append((float(loss), len(batch)))
        assignments.append(indices.cpu().numpy())
    mean_loss = sum(loss * n for loss, n in losses) / len(embeddings)
    return mean_loss, np.concatenate(assignments)


def train_rqvae(data_dir: Path = DATA_DIR, device: str = "cuda:0", epochs: int = EPOCHS) -> Path:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    embeddings = load_embeddings(data_dir)
    if len(embeddings) < max(MODEL_CONFIG["num_emb_list"]):
        raise ValueError("K-Means needs at least as many diseases as codebook entries")

    model = RQVAE(**MODEL_CONFIG).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    checkpoint_path = data_dir / CHECKPOINT
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = checkpoint_path.parent / "training_metrics.jsonl"
    embedding_sha256 = file_hash(data_dir / EMBEDDINGS)
    warmup_steps = WARMUP_EPOCHS * int(np.ceil(len(embeddings) / BATCH_SIZE))
    step, best_loss = 0, float("inf")

    with metrics_path.open("w", encoding="utf-8") as metrics:
        for epoch in range(1, epochs + 1):
            model.train()
            order = torch.randperm(len(embeddings)).numpy()
            for start in range(0, len(order), BATCH_SIZE):
                batch = torch.from_numpy(embeddings[order[start : start + BATCH_SIZE]]).to(device)
                optimizer.zero_grad(set_to_none=True)
                output, quant_loss, _ = model(batch, use_sk=True)
                loss, _ = model.compute_loss(output, quant_loss, xs=batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                step += 1
                optimizer.param_groups[0]["lr"] = LEARNING_RATE * min(1.0, step / warmup_steps)
                optimizer.step()

            if epoch % EVAL_EVERY and epoch != epochs:
                continue
            eval_loss, indices = evaluate(model, embeddings, device)
            unique_sids = len({tuple(row) for row in indices})
            record = {
                "epoch": epoch,
                "eval_loss": eval_loss,
                "collision_rate": (len(embeddings) - unique_sids) / len(embeddings),
            }
            print(json.dumps(record), flush=True)
            metrics.write(json.dumps(record) + "\n")
            metrics.flush()
            if eval_loss < best_loss:
                best_loss = eval_loss
                torch.save(
                    {
                        "epoch": epoch,
                        "model_config": MODEL_CONFIG,
                        "state_dict": model.state_dict(),
                        "embedding_sha256": embedding_sha256,
                        "eval_loss": eval_loss,
                    },
                    checkpoint_path,
                )

    save_json(
        checkpoint_path.parent / "training_manifest.json",
        {
            "checkpoint": str(CHECKPOINT),
            "embedding_file": str(EMBEDDINGS),
            "embedding_sha256": embedding_sha256,
            "selection_metric": "full_corpus_eval_loss",
            "best_eval_loss": best_loss,
            "epochs": epochs,
            "seed": SEED,
        },
    )
    return checkpoint_path


@torch.inference_mode()
def assign_sids(model: RQVAE, embeddings: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    return np.concatenate(
        [model.get_indices(batch, use_sk=False).cpu().numpy() for batch in batches(embeddings, 512, device)]
    )


def groups_with_collisions(indices: np.ndarray) -> list[list[int]]:
    groups = defaultdict(list)
    for position, row in enumerate(indices):
        groups[tuple(int(code) for code in row)].append(position)
    return [positions for positions in groups.values() if len(positions) > 1]


def build_sid(data_dir: Path = DATA_DIR, device: str = "cuda:0") -> Path:
    embeddings = load_embeddings(data_dir)
    disease_ids = load_disease_ids(data_dir, len(embeddings))
    checkpoint_path = data_dir / CHECKPOINT
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    embedding_sha256 = file_hash(data_dir / EMBEDDINGS)
    if checkpoint["embedding_sha256"] != embedding_sha256:
        raise ValueError("checkpoint and disease embeddings do not match")

    model = RQVAE(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    indices = assign_sids(model, embeddings, device)
    initial_unique = len({tuple(row) for row in indices})

    for quantizer in model.rq.vq_layers[:-1]:
        quantizer.sk_epsilon = 0.0
    model.rq.vq_layers[-1].sk_epsilon = REPAIR_EPSILON
    rounds = 0
    for _ in range(REPAIR_ROUNDS):
        collisions = groups_with_collisions(indices)
        if not collisions:
            break
        for positions in collisions:
            batch = torch.from_numpy(embeddings[positions]).to(device)
            repaired = model.get_indices(batch, use_sk=True).cpu().numpy()
            indices[positions] = repaired
        rounds += 1

    prefixes = ("a", "b", "c")
    sid_index = {
        disease_id: [f"<{prefix}_{int(code)}>" for prefix, code in zip(prefixes, row)]
        for disease_id, row in zip(disease_ids, indices)
    }
    collision_groups = [
        {"sid": "".join(sid_index[disease_ids[positions[0]]]),
         "disease_ids": [disease_ids[position] for position in positions]}
        for positions in groups_with_collisions(indices)
    ]
    index_path = data_dir / SID_INDEX
    save_json(index_path, sid_index)
    report = {
        "disease_count": len(disease_ids),
        "initial_unique_sid_count": initial_unique,
        "initial_collision_rate": (len(disease_ids) - initial_unique) / len(disease_ids),
        "unique_sid_count": len(disease_ids) - sum(len(group["disease_ids"]) - 1 for group in collision_groups),
        "collision_rate": sum(len(group["disease_ids"]) - 1 for group in collision_groups) / len(disease_ids),
        "repair_rounds": rounds,
        "collision_groups": collision_groups,
    }
    save_json(data_dir / "manifest/sid_collision_report.json", report)
    save_json(
        data_dir / "manifest/sid_manifest.json",
        {
            "index_file": str(SID_INDEX),
            "checkpoint": str(CHECKPOINT),
            "embedding_sha256": embedding_sha256,
            "index_sha256": file_hash(index_path),
            "repair_epsilon": REPAIR_EPSILON,
            "repair_rounds": rounds,
        },
    )
    print(json.dumps(report), flush=True)
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "index"))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.stage == "train":
        train_rqvae(args.data_dir, args.device)
    else:
        build_sid(args.data_dir, args.device)


if __name__ == "__main__":
    main()
