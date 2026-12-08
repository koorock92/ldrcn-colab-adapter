"""Train LDRCN on extracted Vimeo or existing RRN LMDB shards."""

import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import random
import sys
import time
from types import ModuleType

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from ldrcn import build_network
from ldrcn.data import VideoDataset, bicubic_downsample
from ldrcn.shard_cache import ShardCache
from ldrcn.y32 import FORMAT as Y32_FORMAT


def experiment_model(network_opt):
    if "file" not in network_opt:
        return build_network(network_opt), None
    if set(network_opt) != {"file"}:
        raise ValueError("For a custom model, network_g should contain only file")

    path = Path(__file__).resolve().parent / network_opt["file"]
    source = path.read_bytes()
    # Execute the same source bytes that will be kept with the checkpoint.
    module = ModuleType(f"ldrcn_custom_{sha256(source).hexdigest()}")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module.Model(), source


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-opt", "--config", type=Path, default=Path("options/train_ldrcn_x2.yml"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Extracted Vimeo-90K Septuplet")
    source.add_argument("--shards-root", type=Path, help="RRN shard folder with manifest.json")
    parser.add_argument("--cache-dir", type=Path, help="Retain and prefetch LMDB shards on local disk")
    parser.add_argument("--output", type=Path, help="Persistent experiment directory")
    parser.add_argument("--resume", type=Path, help="Trusted checkpoint such as last.pt")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--notebook-progress", action="store_true")
    parser.add_argument("--max-steps", type=int, help="Stop after this many batches in this launch")
    parser.add_argument("--max-samples", type=int, help="Smoke test cap per training partition")
    parser.add_argument("--max-partitions", type=int, help="Smoke test cap on training partitions")
    args = parser.parse_args()
    for key in ("max_steps", "max_samples", "max_partitions"):
        value = getattr(args, key)
        if value is not None and value <= 0:
            parser.error(f"{key} must be positive")
    return args


class NotebookProgress:
    """Give the Colab parent process one record per tqdm refresh."""

    def write(self, message):
        if message.strip():
            print("PROGRESS\t" + message.strip(), flush=True)

    def flush(self):
        pass


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def log(path, **values):
    message = json.dumps(values, allow_nan=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")
    print(message, flush=True)


def partition(root, item):
    name = item["name"]
    if Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Invalid shard name: {name}")
    return root / name


def make_scaler(enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def train_partition(model, optimizer, scaler, dataset, *, batch_size, workers, prefetch_factor, device,
                    seed, skip, on_batch, description, progress_file):
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed)).tolist()
    remaining = order[skip * batch_size:]
    worker_options = {"prefetch_factor": prefetch_factor} if workers else {}
    loader = DataLoader(dataset, sampler=remaining, batch_size=batch_size,
                        num_workers=workers, pin_memory=device.type == "cuda",
                        **worker_options)
    total_batches = ceil(len(dataset) / batch_size)
    progress_reported = 0.0
    if progress_file is not None:
        print(json.dumps(dict(event="shard_batches", batch=skip, batches=total_batches)), flush=True)
    model.train()
    with tqdm(total=total_batches, initial=skip, desc=description,
              unit="batch", mininterval=1, ascii=True, disable=progress_file is not None) as progress:
        fetch_started = time.perf_counter()
        for batch, payload in enumerate(loader, start=skip + 1):
            data_wait = time.perf_counter() - fetch_started
            if dataset.hr_only:
                hr = payload.to(device, non_blocking=True)
                lr = bicubic_downsample(hr.flatten(0, 1), dataset.scale).unflatten(0, hr.shape[:2])
            else:
                lr, hr = (tensor.to(device, non_blocking=True) for tensor in payload)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                sr, _ = model.forward_sequence(lr)
                loss = F.mse_loss(sr.float(), hr)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            stop, status = on_batch(batch, loss.detach(), data_wait)
            if status:
                progress.set_postfix(status, refresh=False)
            progress.update()
            now = time.perf_counter()
            if progress_file is not None and (now - progress_reported >= 1 or batch == total_batches or stop):
                print(json.dumps(dict(event="shard_batches", batch=batch, batches=total_batches)), flush=True)
                progress_reported = now
            if stop:
                return True
            fetch_started = time.perf_counter()
    return False


def ssim_per_frame(prediction, target):
    """Y-channel SSIM with valid Gaussian windows and a [0, 1] data range."""
    radius = min(5, (min(prediction.shape[-2:]) - 1) // 2)
    axis = torch.arange(-radius, radius + 1, device=prediction.device, dtype=prediction.dtype)
    weights = (-axis.square() / (2 * 1.5**2)).exp()
    weights = weights / weights.sum()
    window = torch.outer(weights, weights)[None, None]
    statistics = torch.cat((prediction, target, prediction.square(),
                            target.square(), prediction * target), dim=0)
    mean_x, mean_y, second_x, second_y, joint = F.conv2d(statistics, window).chunk(5)
    mean_x_sq, mean_y_sq, mean_xy = mean_x.square(), mean_y.square(), mean_x * mean_y
    variance_x = (second_x - mean_x_sq).clamp_min(0)
    variance_y = (second_y - mean_y_sq).clamp_min(0)
    covariance = joint - mean_xy
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mean_xy + c1) * (2 * covariance + c2)
             / ((mean_x_sq + mean_y_sq + c1) * (variance_x + variance_y + c2)))
    return score.mean(dim=(1, 2, 3))


@torch.no_grad()
def validate(model, dataset, device, crop, progress_file):
    model.eval()
    psnr_total = ssim_total = 0.0
    count = 0
    with tqdm(DataLoader(dataset, batch_size=1), desc="Validation", unit="clip",
              mininterval=1, ascii=True, file=progress_file) as progress:
        for lr, hr in progress:
            if 2 * crop >= min(hr.shape[-2:]):
                raise ValueError("Validation crop_border leaves no pixels")
            sr, _ = model.forward_sequence(lr.to(device))
            prediction = sr.float().clamp(0, 1).flatten(0, 1)
            target = hr.to(device).flatten(0, 1)
            if crop:
                prediction = prediction[..., crop:-crop, crop:-crop]
                target = target[..., crop:-crop, crop:-crop]
            mse = (prediction - target).square().mean(dim=(1, 2, 3))
            psnr = -10 * mse.clamp_min(1e-12).log10()
            ssim = ssim_per_frame(prediction, target)
            psnr_sum, ssim_sum = torch.stack((psnr.double().sum(), ssim.double().sum())).tolist()
            psnr_total += psnr_sum
            ssim_total += ssim_sum
            count += len(psnr)
            progress.set_postfix(psnr_y=f"{psnr_total / count:.2f}",
                                 ssim_y=f"{ssim_total / count:.4f}", refresh=False)
    return psnr_total / count, ssim_total / count


def main():
    args = options()
    opt = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    progress_file = NotebookProgress() if args.notebook_progress else None
    train_opt = opt["train"]
    yaml_amp = train_opt.pop("amp", False)
    if type(yaml_amp) is not bool:
        raise ValueError("train.amp must be true or false")
    args.amp = args.amp or yaml_amp
    data_opt = opt["datasets"]["train"]
    bi_device = data_opt.get("bi_device", "cpu")
    if bi_device not in ("cpu", "cuda"):
        raise ValueError("datasets.train.bi_device must be cpu or cuda")
    if bi_device == "cpu":
        # Older checkpoints did not include the default CPU reader setting.
        data_opt.pop("bi_device", None)
    val_opt = opt["val"]
    seed = opt["manual_seed"]
    configured_workers = data_opt.pop("num_worker_per_gpu", 2)
    workers = configured_workers if args.workers is None else args.workers
    prefetch_factor = data_opt.pop("prefetch_factor", 2)
    if type(workers) is not int or workers < 0:
        raise ValueError("num_worker_per_gpu must be a nonnegative integer")
    if type(prefetch_factor) is not int or prefetch_factor < 1:
        raise ValueError("prefetch_factor must be a positive integer")
    torch.manual_seed(seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    if args.amp and device.type != "cuda":
        raise ValueError("--amp requires CUDA")
    if bi_device == "cuda" and device.type != "cuda":
        raise ValueError("datasets.train.bi_device: cuda requires CUDA training")
    model, model_source = experiment_model(opt["network_g"])
    scale = model.scale
    if model_source is not None:
        if type(scale) is not int or scale < 1:
            raise ValueError("custom Model.scale must be a positive integer")
        if data_opt["gt_size"] % scale:
            raise ValueError("datasets.train.gt_size must be divisible by custom Model.scale")
        val_opt.setdefault("crop_border", scale)
    if model.input_channels != 1:
        raise ValueError("This trainer expects a one-channel Y model")
    model.to(device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = train_opt["cudnn_benchmark"]
        if train_opt["channels_last"]:
            model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), **train_opt["optim_g"])
    # Config uses one-based epoch labels. MultiStepLR counts completed epochs.
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[epoch - 1 for epoch in train_opt["milestones"]],
        gamma=train_opt["gamma"],
    )
    scaler = make_scaler(args.amp)

    if args.shards_root:
        manifest = json.loads((args.shards_root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") not in ("vimeo90k-lmdb-shards-v1", Y32_FORMAT):
            raise ValueError("Unsupported RRN shard manifest format")
        partitions = [partition(args.shards_root, item) for item in manifest["train_shards"]]
        partition_sizes = [item["samples"] for item in manifest["train_shards"]]
        val_source = partition(args.shards_root, manifest["validation_shard"])
        kind = "y32" if manifest["format"] == Y32_FORMAT else "lmdb"
    else:
        partitions, val_source, kind = [args.data], args.data, "vimeo"
        partition_sizes = [len(VideoDataset(args.data, kind=kind, split="train", scale=scale))]
    partitions = partitions[:args.max_partitions]
    if not partitions:
        raise ValueError("No training partitions")
    if args.cache_dir and args.data:
        raise ValueError("--cache-dir is for LMDB shards; use --data on a local extracted folder")
    partition_sizes = partition_sizes[:args.max_partitions]
    if args.max_samples is not None:
        partition_sizes = [min(size, args.max_samples) for size in partition_sizes]
    steps_per_epoch = sum(
        ceil(size / data_opt["batch_size_per_gpu"]) for size in partition_sizes
    )
    total_steps = train_opt["epochs"] * steps_per_epoch

    output = args.output or Path("experiments") / opt["name"]
    output.mkdir(parents=True, exist_ok=True)
    metrics = output / "metrics.jsonl"
    if not args.resume and (output / "last.pt").exists():
        raise FileExistsError(f"{output} already has a run. Use --resume or a new output directory.")
    if kind == "y32":
        original_root = Path(manifest["original_training_root"])
        original_manifest = manifest["source_manifest"]
        if ([item["source"] for item in manifest["train_shards"]] != original_manifest["train_shards"]
                or manifest["validation_shard"]["source"] != original_manifest["validation_shard"]
                or [(item["name"], item["samples"]) for item in manifest["train_shards"]]
                != [(item["name"], item["samples"]) for item in original_manifest["train_shards"]]
                or manifest["validation_shard"]["name"] != original_manifest["validation_shard"]["name"]):
            raise ValueError("Y32 manifest has mismatched original shard identities")
        signature_paths = [str((original_root / p.name).resolve()) for p in partitions]
    else:
        original_manifest = manifest if kind == "lmdb" else None
        signature_paths = [str(p.resolve()) for p in partitions]
    signature = dict(options=opt, kind="lmdb" if kind == "y32" else kind, partitions=signature_paths,
                     manifest=original_manifest,
                     max_samples=args.max_samples, amp=args.amp)
    if model_source is not None:
        signature["custom_model_sha256"] = sha256(model_source).hexdigest()
    epoch, shard, batch, step = 1, 0, 0, 0
    best = None
    validation = {}
    last_epoch = {}
    epoch_saved_seconds = 0.0
    epoch_timing_complete = True
    if args.resume:
        # Only load a checkpoint you created or trust.
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        saved_signature = checkpoint["signature"]
        saved_data_opt = saved_signature["options"]["datasets"]["train"]
        saved_data_opt.pop("num_worker_per_gpu", None)
        saved_data_opt.pop("prefetch_factor", None)
        if saved_signature.get("custom_model_sha256") != signature.get("custom_model_sha256"):
            raise ValueError("The custom model source changed. Use a new experiment name to train it.")
        if saved_signature != signature:
            raise ValueError("Resume requires the same resolved experiment settings and data source")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        epoch, shard, batch, step = checkpoint["cursor"]
        best = checkpoint["best_psnr"]
        validation = checkpoint.get("last_validation", {})
        last_epoch = checkpoint.get("last_epoch", {})
        epoch_saved_seconds = checkpoint.get("epoch_elapsed_seconds", 0.0)
        epoch_timing_complete = checkpoint.get("epoch_timing_complete", not (shard or batch))
    model_counts = dict(
        total=sum(value.numel() for value in model.parameters()),
        trainable=sum(value.numel() for value in model.parameters() if value.requires_grad),
    )
    resolved = {**signature, "reader": kind, "active_shard_root": str(args.shards_root or args.data),
                "model_parameters": model_counts,
                "loader": dict(num_worker_per_gpu=workers, prefetch_factor=prefetch_factor,
                               bi_device=bi_device)}
    (output / "options.yml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    if model_source is not None:
        (output / "model_source.py").write_bytes(model_source)

    epoch_started = time.monotonic()

    def epoch_elapsed():
        return epoch_saved_seconds + time.monotonic() - epoch_started

    def save(name="last.pt"):
        save_checkpoint(output / name, dict(
            signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
            cursor=(epoch, shard, batch, step), best_psnr=best,
            last_validation=validation, last_epoch=last_epoch,
            epoch_elapsed_seconds=epoch_elapsed(), epoch_timing_complete=epoch_timing_complete,
        ))
        log(metrics, event="checkpoint", step=step, name=name)

    launched_step = step
    last_log_step = step
    last_log_time = time.monotonic()
    interval_data_wait = 0.0
    log(metrics, event="start", epoch=epoch, shard=shard, batch=batch, step=step,
        epochs=train_opt["epochs"], shards=len(partitions), total_steps=total_steps,
        steps_per_epoch=steps_per_epoch, model_parameters=model_counts,
        last_validation=validation, last_epoch=last_epoch,
        train_names=[source.name for source in partitions],
        train_cache_names=[source.name for source in partitions] if args.cache_dir else [],
        validation_name=val_source.name if args.cache_dir else None,
        val_epoch_freq=val_opt["epoch_freq"], val_max_samples=val_opt["max_samples"],
        workers=workers, prefetch_factor=prefetch_factor,
        device=str(device), amp=args.amp, best_psnr_y=best)

    def on_batch(completed_batch, loss, data_wait):
        nonlocal batch, step, last_log_step, last_log_time, interval_data_wait
        batch = completed_batch
        step += 1
        interval_data_wait += data_wait
        stop = args.max_steps is not None and step - launched_step >= args.max_steps
        status = None
        if step == launched_step + 1 or step % opt["logger"]["print_freq"] == 0 or stop:
            now = time.monotonic()
            rate = (step - last_log_step) / max(now - last_log_time, 1e-6)
            data_wait_ms = 1000 * interval_data_wait / (step - last_log_step)
            loss_value = loss.item()
            lr = optimizer.param_groups[0]["lr"]
            log(metrics, event="train", epoch=epoch, shard=shard, batch=batch, step=step,
                loss=loss_value, lr=lr, steps_per_second=rate, data_wait_ms=data_wait_ms,
                epoch_elapsed_seconds=epoch_elapsed())
            last_log_step, last_log_time = step, now
            interval_data_wait = 0.0
            status = dict(loss=f"{loss_value:.5g}", lr=f"{lr:.4g}", step=step,
                          data_wait_ms=f"{data_wait_ms:.0f}")
        if stop or step % opt["logger"]["save_checkpoint_freq"] == 0:
            save()
        return stop, status

    with ShardCache(args.cache_dir) as cache:
        if args.cache_dir:
            cached = [source.name for source in [*partitions, val_source] if cache.is_cached(source)]
            log(metrics, event="cache_inventory", ready=cached)
        while epoch <= train_opt["epochs"]:
            order = list(range(len(partitions)))
            random.Random(seed + epoch).shuffle(order)
            log(metrics, event="epoch_order", epoch=epoch,
                order=[partitions[index].name for index in order], completed=shard,
                epoch_elapsed_seconds=epoch_elapsed(), epoch_timing_complete=epoch_timing_complete)
            while shard < len(order):
                index = order[shard]
                log(metrics, event="partition", epoch=epoch, shard=shard, source=str(partitions[index]),
                    batch=batch, step=step)
                partition_seed = seed + epoch * 1000003 + index * 10000019
                staged = cache.get(partitions[index])
                if shard + 1 < len(order):
                    cache.prefetch(partitions[order[shard + 1]])
                elif epoch % val_opt["epoch_freq"] == 0:
                    cache.prefetch(val_source)
                dataset = VideoDataset(staged, kind=kind, split="train", scale=scale,
                                       crop=data_opt["gt_size"], seed=partition_seed,
                                       limit=args.max_samples, hr_only=bi_device == "cuda")
                try:
                    stop = train_partition(model, optimizer, scaler, dataset,
                                           batch_size=data_opt["batch_size_per_gpu"], workers=workers,
                                           prefetch_factor=prefetch_factor,
                                           device=device, seed=partition_seed, skip=batch, on_batch=on_batch,
                                           description=f"Epoch {epoch}/{train_opt['epochs']} shard {shard + 1}/{len(order)}",
                                           progress_file=progress_file)
                finally:
                    dataset.close()
                if stop:
                    return
                shard += 1
                batch = 0
                save()
                log(metrics, event="partition_done", epoch=epoch, name=partitions[index].name, step=step)

            improved = False
            if epoch % val_opt["epoch_freq"] == 0:
                log(metrics, event="validating", epoch=epoch, step=step)
                staged = cache.get(val_source)
                dataset = VideoDataset(staged, kind=kind, split="test", scale=scale,
                                       limit=val_opt["max_samples"])
                try:
                    validation_started = time.monotonic()
                    psnr, ssim = validate(model, dataset, device, val_opt["crop_border"], progress_file)
                finally:
                    dataset.close()
                improved = best is None or psnr > best
                if improved:
                    best = psnr
                validation = dict(epoch=epoch, psnr_y=psnr, ssim_y=ssim,
                                  validation_seconds=time.monotonic() - validation_started)
                log(metrics, event="validation", step=step, last_validation=validation,
                    best_psnr_y=best, **validation)
            scheduler.step()
            last_epoch = dict(epoch=epoch, seconds=epoch_elapsed(), complete=epoch_timing_complete)
            epoch, shard, batch = epoch + 1, 0, 0
            epoch_saved_seconds = 0.0
            epoch_timing_complete = True
            epoch_started = time.monotonic()
            if improved:
                save("best.pt")
            save()
            log(metrics, event="epoch_done", step=step, last_epoch=last_epoch)
    log(metrics, event="done", step=step, best_psnr_y=best)


if __name__ == "__main__":
    main()
