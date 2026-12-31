"""Adapt MolT5 to polyimide p-SMILES and fine-tune it on Tg ranges."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import random

import numpy as np
import pandas as pd
import torch
import transformers
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import T5Config, T5ForConditionalGeneration, get_linear_schedule_with_warmup

from pi_tokenizer import (
    CharTokenizer, DOMAIN_PROMPT, PROMPT_WEIGHTS, build_vocab, conditional_prompts,
)

ENCODER_LENGTH = 32
DECODER_LENGTH = 176
SPLIT_SEED = 42
EPOCHS = {"domain": 30, "conditional": 120}
ROOT = Path(__file__).resolve().parents[1]
DOMAIN_NAME = "PI1M_Polyimides_16894.csv"
TG_NAME = "polyimide_p-smiles_Tg_DSC_459.csv"
PI_MODEL = "PI_language_model__best"
TG_MODEL = "property_conditioned_PI_generative_model_best"
VAL_FRACTION = {"domain": 0.05, "conditional": 0.10}
LEARNING_RATE = 3e-5
GRAD_CLIP = 1.0


def split_indices(n, val_ratio, seed=SPLIT_SEED):
    """Reproduce torch.random_split, including the ordering inside each split."""
    n_val = max(1, int(n * val_ratio))
    if not 0 < n_val < n:
        raise ValueError("Each split must have at least one example")
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return perm[:-n_val], perm[-n_val:]


def add_conditions(frame):
    """Assign the labels in Tables S2 and S3 before the random split."""
    tg = pd.to_numeric(frame["tg_c"])
    if not np.isfinite(tg).all():
        raise ValueError("All Tg values must be finite numbers in degrees Celsius")
    ids, edges = pd.qcut(tg, q=12, labels=False, retbins=True, duplicates="drop")
    tags = ids.map(lambda b: f"B{b:02d}")
    if tags.nunique() != 12:
        raise ValueError("Cannot construct 12 quantile bins. Check the number of distinct Tg values.")
    frame["bin"] = tags
    low, mid = tg.quantile([0.33, 0.66])
    frame["q5"] = (np.floor(tg / 5) * 5).astype(int)
    frame["band"] = np.select([tg <= low, tg <= mid], ["low", "mid"], default="high")
    bins = {tag: dict(count=len(group), min=float(group.min()),
                      max=float(group.max()), mean=float(group.mean()))
            for tag, group in tg.groupby(tags)}
    return {"n_bins": len(bins), "bins": bins, "edges_c": edges.tolist(),
            "band_edges_c": [float(low), float(mid)]}


def prepare_data(stage, path, previous=None):
    """Preserve source order and repeated Tg measurements."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing {stage} CSV: {path}. See --help for path overrides.")
    src = pd.read_csv(path, encoding="utf-8-sig")
    if "SMILES" not in src:
        raise ValueError(f"{path.name} is missing the SMILES column")
    frame = pd.DataFrame({"smiles": src["SMILES"].fillna("").astype(str).str.strip()})
    # Row numbers count data records starting at one, excluding the header.
    frame["source_row"] = np.arange(1, len(src) + 1)
    valid = ~frame.smiles.str.lower().isin(["", "nan"])
    if stage == "domain":
        frame = frame[valid & (frame.smiles.str.len() <= 165)].drop_duplicates("smiles")
        tok = CharTokenizer(build_vocab(frame.smiles))
        bins = None
    else:
        if previous is None:
            raise ValueError("Conditional training requires the domain tokenizer.")
        tok = previous
        if "Property" not in src:
            raise ValueError(f"{path.name} is missing the Property column (Tg in Celsius)")
        frame["tg_c"] = pd.to_numeric(src["Property"], errors="coerce")
        frame = frame.loc[valid & frame.tg_c.notna()].copy()
        bins = add_conditions(frame)
    frame = frame.reset_index(drop=True)
    train, val = split_indices(len(frame), VAL_FRACTION[stage])
    unknown = sorted(set("".join(frame.smiles)) - set(tok.vocab))
    print(f"{stage}: rows={len(frame)}, train={len(train)}, validation={len(val)}, "
          f"vocab={len(tok)}, truncated={int((frame.smiles.str.len() >= DECODER_LENGTH).sum())}, "
          f"unknown structure characters={unknown}", flush=True)
    if bins:
        print("Tg bin counts:", {k: v["count"] for k, v in bins["bins"].items()})
    return frame, tok, bins, train, val


def split_table(frame, train_ids, val_ids):
    """Map the ordered split back to CSV rows without copying structures."""
    table = frame.iloc[train_ids + val_ids].drop(columns="smiles").copy()
    table["split"] = ["train"] * len(train_ids) + ["val"] * len(val_ids)
    table["split_order"] = table.groupby("split").cumcount() + 1
    table["truncated"] = frame.smiles.str.len() >= DECODER_LENGTH
    return table.reset_index(drop=True)


def check_release(root, first, second):
    """Compare the reconstructed inputs with the distributed reference files."""
    reference = root / "data" / "metadata"
    for name, data in [("domain", first), ("pi_tg", second)]:
        frame, _, _, train_ids, val_ids = data
        expected = pd.read_csv(reference / f"{name}_split.csv")
        pd.testing.assert_frame_equal(split_table(frame, train_ids, val_ids), expected,
                                      check_exact=True, check_dtype=False)
    for name in (PI_MODEL, TG_MODEL):
        saved = CharTokenizer.from_pretrained(root / "model" / name)
        if first[1].vocab != saved.vocab or first[1].all_special_ids != saved.all_special_ids:
            raise ValueError(f"Token IDs differ from {name}.")
    path = root / "model" / TG_MODEL / "binning_info.json"
    saved_bins = json.loads(path.read_text(encoding="utf-8"))["bins"]
    table = pd.read_csv(reference / "tg_bins.csv").set_index("bin")
    edges = second[2]["edges_c"]
    np.testing.assert_allclose(table.lower_edge_c, edges[:-1], rtol=1e-12)
    np.testing.assert_allclose(table.upper_edge_c, edges[1:], rtol=1e-12)
    for tag, stats in second[2]["bins"].items():
        for key, value in stats.items():
            if not math.isclose(value, saved_bins[tag][key], rel_tol=1e-12):
                raise ValueError(f"Checkpoint mismatch in {tag} ({key}).")
    print("Verified both row splits, token IDs and Tg statistics against the release.")


class PISequences(Dataset):
    """Training and validation share the same prompt sampler."""

    def __init__(self, frame, tokenizer, seed):
        self.tokenizer = tokenizer
        self.smiles = frame.smiles.tolist()
        self.rng = random.Random(seed)
        self.prompts = None
        if "band" in frame:
            self.prompts = [conditional_prompts(r.bin, r.q5, r.band)
                            for r in frame.itertuples()]

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, index):
        prompt = DOMAIN_PROMPT
        if self.prompts is not None:
            prompt = self.rng.choices(self.prompts[index], weights=PROMPT_WEIGHTS, k=1)[0]
        kwargs = dict(padding="max_length", truncation=True, return_tensors="pt")
        enc = self.tokenizer(prompt, max_length=ENCODER_LENGTH, **kwargs)
        dec = self.tokenizer(self.smiles[index], max_length=DECODER_LENGTH, **kwargs)
        labels = dec["input_ids"][0]
        # T5 shifts labels internally. -100 excludes padding from cross-entropy.
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {**{k: v[0] for k, v in enc.items()}, "labels": labels}


def initialize_model(stage, path, tokenizer):
    if path is None:  # Only the offline smoke test creates random weights.
        model = T5ForConditionalGeneration(T5Config(
            vocab_size=128, d_model=32, d_ff=64, num_heads=2, d_kv=16,
            num_layers=1, num_decoder_layers=1, tie_word_embeddings=False,
            feed_forward_proj="gated-gelu",
        ))
    else:
        weights = [path / "model.safetensors", path / "pytorch_model.bin"]
        if not (path / "config.json").is_file() or not any(
            p.is_file() and p.stat().st_size > 1024 for p in weights
        ):
            raise FileNotFoundError(f"Missing model weights in {path.name}. See README.md.")
        if stage == "conditional":
            previous = CharTokenizer.from_pretrained(path)
            if previous.vocab != tokenizer.vocab or previous.all_special_ids != tokenizer.all_special_ids:
                raise ValueError("Stage 1 and stage 2 require identical character token IDs")
        model = T5ForConditionalGeneration.from_pretrained(str(path), local_files_only=True)

    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        if stage != "domain":
            raise ValueError("The domain checkpoint does not match the character vocabulary")
        # Keep the first embedding rows when adapting the vocabulary.
        model.resize_token_embeddings(len(tokenizer))
    for config in (model.config, model.generation_config):
        config.pad_token_id = tokenizer.pad_token_id
        config.eos_token_id = tokenizer.eos_token_id
        config.decoder_start_token_id = tokenizer.pad_token_id
    model.config.name_or_path = ""
    return model


def schedule(optimizer, stage, total_steps):
    """Stage 1 uses a per-step schedule. Stage 2 steps after validation."""
    if stage == "conditional":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=4,
            threshold=1e-4, threshold_mode="rel", min_lr=3e-6,
        )
    return get_linear_schedule_with_warmup(optimizer, int(0.06 * total_steps), total_steps)


def run_epoch(model, loader, device, optimizer=None, step_scheduler=None):
    """Report the arithmetic mean of batch losses, including the last batch."""
    training = optimizer is not None
    model.train(training)
    total, count, skipped = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
            value = loss.item()
            if training and step_scheduler is None and math.isnan(value):
                skipped += 1
                continue
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite loss")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                if step_scheduler is not None:
                    step_scheduler.step()
            total += value
            count += 1
    if not count:
        raise RuntimeError("No finite batches in epoch")
    return total / count, skipped


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def train(stage, model_dir, output, source, prepared, device, epochs, batch_size, seed, smoke=False):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {output}. Set --output to a fresh directory.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    frame, tok, bins, train_ids, val_ids = prepared
    if smoke:
        train_ids, val_ids = train_ids[:4], val_ids[:2]
    data = PISequences(frame, tok, seed)
    train_loader = DataLoader(Subset(data, train_ids), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(data, val_ids), batch_size=batch_size, shuffle=False)
    model = initialize_model(stage, model_dir, tok).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = schedule(optimizer, stage, len(train_loader) * epochs)
    domain = stage == "domain"
    patience, min_delta = (5, 0.0) if domain else (12, 1e-6)
    output.mkdir(parents=True, exist_ok=True)
    meta = dict(stage=stage, smoke=smoke, device=device, epochs=epochs, seed=seed,
                split_seed=SPLIT_SEED, batch_size=batch_size, steps_per_epoch=len(train_loader),
                train_size=len(train_ids), validation_size=len(val_ids), lr=LEARNING_RATE,
                optimizer="AdamW", weight_decay=optimizer.defaults["weight_decay"],
                gradient_clip=GRAD_CLIP, patience=patience, min_delta=min_delta,
                schedule=type(scheduler).__name__, cuda=torch.version.cuda,
                prompt_weights=None if domain else PROMPT_WEIGHTS,
                max_encoder_tokens=ENCODER_LENGTH, max_decoder_tokens=DECODER_LENGTH,
                train_truncated=sum(len(data.smiles[i]) >= DECODER_LENGTH for i in train_ids),
                val_truncated=sum(len(data.smiles[i]) >= DECODER_LENGTH for i in val_ids),
                data_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                python=platform.python_version(), torch=torch.__version__,
                transformers=transformers.__version__, pandas=pd.__version__, numpy=np.__version__)
    split_table(frame, train_ids, val_ids).to_csv(output / "split.csv", index=False)
    save_json(output / "run.json", meta)
    if bins:
        save_json(output / "binning_info.json", bins)
    print(f"{stage}: {len(train_ids)} train / {len(val_ids)} val, {device}, {epochs} epoch(s)",
          flush=True)
    best, bad_epochs, adjusted = math.inf, 0, False
    best_dir = output / "best"
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        log = csv.writer(stream)
        log.writerow(["epoch", "train_loss", "val_loss", "lr_end", "skipped_batches",
                      "best", "lr_next", "lr_reset"])
        for epoch in range(1, epochs + 1):
            train_loss, skipped = run_epoch(model, train_loader, device, optimizer,
                                            scheduler if domain else None)
            val_loss, _ = run_epoch(model, val_loader, device)
            lr = optimizer.param_groups[0]["lr"]
            improved = val_loss < best - min_delta
            if improved:
                best, bad_epochs = val_loss, 0
                model.save_pretrained(best_dir, safe_serialization=True)
                tok.save_pretrained(best_dir)
                if bins:
                    save_json(best_dir / "binning_info.json", bins)
                save_json(output / "best_epoch.json", dict(epoch=epoch, val_loss=best))
            else:
                bad_epochs += 1
            reset = False
            if not domain:
                scheduler.step(val_loss)
                # Reset the rate once, keeping the scheduler's internal counters.
                if not adjusted and bad_epochs >= 8:
                    for group in optimizer.param_groups:
                        group["lr"] = 1e-5
                    adjusted, reset, bad_epochs = True, True, 0
            log.writerow([epoch, train_loss, val_loss, lr, skipped, int(improved),
                          optimizer.param_groups[0]["lr"], int(reset)])
            stream.flush()
            print(f"{stage} epoch {epoch}: train={train_loss:.5f} val={val_loss:.5f} "
                  f"lr={lr:.3g}" + (" [best]" if improved else ""), flush=True)
            if bad_epochs >= patience:
                break
    return best_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "smoke", "domain", "conditional", "both"])
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root")
    parser.add_argument("--domain-csv", type=Path, help="Stage 1 CSV with SMILES")
    parser.add_argument("--tg-csv", type=Path, help="Stage 2 CSV with SMILES and Property (Celsius)")
    parser.add_argument("--base-model", type=Path, help="Local MolT5-base directory")
    parser.add_argument("--domain-checkpoint", type=Path, help="Stage 1 best/ for conditional only")
    parser.add_argument("--output", type=Path, help="New run directory, always contains stage subfolders")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--domain-epochs", type=int, default=EPOCHS["domain"])
    parser.add_argument("--conditional-epochs", type=int, default=EPOCHS["conditional"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42, help="Training seed. Split seed stays 42.")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.domain_epochs, args.conditional_epochs) < 1:
        parser.error("Epochs and batch size must be positive.")
    if args.domain_checkpoint and args.stage != "conditional":
        parser.error("Use --domain-checkpoint only with conditional.")
    domain_csv = args.domain_csv or args.root / "data" / DOMAIN_NAME
    tg_csv = args.tg_csv or args.root / "data" / TG_NAME
    base = args.base_model or args.root / "model" / "molT5_base_model" / "main"
    checkpoint = args.domain_checkpoint or args.root / "model" / PI_MODEL
    smoke = args.stage == "smoke"
    domain = args.stage != "conditional"
    conditional = args.stage != "domain"

    # Validate both inputs before starting a long two-stage run.
    if domain:
        first = prepare_data("domain", domain_csv)
        tokenizer = first[1]
    else:
        tokenizer = CharTokenizer.from_pretrained(checkpoint)
    if conditional:
        second = prepare_data("conditional", tg_csv, tokenizer)
    if args.stage == "check":
        if not args.domain_csv and not args.tg_csv:
            check_release(args.root, first, second)
        print("Input checks passed. No model weights were loaded.")
        return

    device = args.device
    if smoke:
        # A complete two-stage hand-off test, independent of the pretrained weights.
        torch.set_num_threads(1)
        device = "cpu"
    elif device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install a compatible CUDA build.")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = args.output or args.root / "runs" / (args.stage + "-" + stamp)
    if output.exists() and any(output.iterdir()):
        parser.error("Output is not empty. Use a new --output directory.")
    batch_size = 2 if smoke else args.batch_size
    print(f"Run: {output.name}", flush=True)
    if domain:
        best = train("domain", None if smoke else base, output / "domain", domain_csv,
                     first, device, 1 if smoke else args.domain_epochs, batch_size, args.seed, smoke)
    else:
        best = checkpoint
    if conditional:
        # Reload the best validation checkpoint from disk, never the last epoch.
        train("conditional", best, output / "conditional", tg_csv, second, device,
              1 if smoke else args.conditional_epochs, batch_size, args.seed, smoke)
    if smoke:
        print("Smoke test passed. These tiny random models are for software testing only.")


if __name__ == "__main__":
    main()
