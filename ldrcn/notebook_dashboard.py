"""Single updating Colab panel for the LDRCN trainer subprocess."""

from html import escape
import json
from pathlib import Path
import subprocess


def format_metric(value, digits=4):
    return f"{value:.{digits}g}" if value is not None else "—"


def format_duration(seconds):
    hours, rest = divmod(round(seconds), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours} 小時 {minutes:02d} 分 {seconds:02d} 秒" if hours else f"{minutes} 分 {seconds:02d} 秒"


class TrainingDashboard:
    def __init__(self, name):
        self.name = name
        self.state = {}
        self.progress = ""
        self.staging = None
        self.ready_shards = set()
        self.cache_status = {}
        self.trained_shards = set()
        self.active_shard = None
        self.shard_batches = None
        self.shard_start_step = 0
        self.status = "啟動中"

    def consume(self, line):
        if line.startswith("PROGRESS\t"):
            self.progress = line.split("\t", 1)[1].strip()
            return True
        if not line.startswith("{"):
            return False
        try:
            event = json.loads(line)
        except ValueError:
            return False
        kind = event.get("event")
        if kind == "shard_cache":
            self.staging = event
            self.cache_status[event["name"]] = event["status"]
            if event["status"] in ("ready", "hit"):
                self.ready_shards.add(event["name"])
            return True
        if kind == "cache_inventory":
            self.ready_shards.update(event["ready"])
            return True
        if kind == "epoch_order":
            self.state["epoch"] = event["epoch"]
            self.state["order"] = event["order"]
            self.state["epoch_elapsed_seconds"] = event.get("epoch_elapsed_seconds")
            self.state["epoch_timing_complete"] = event.get("epoch_timing_complete", True)
            self.trained_shards = set(event["order"][:event["completed"]])
            self.active_shard = self.shard_batches = None
            return True
        if kind == "partition_done":
            self.trained_shards.add(event["name"])
            self.state["step"] = event["step"]
            return True
        if kind == "shard_batches":
            self.shard_batches = (event["batch"], event["batches"])
            self.state["step"] = self.shard_start_step + event["batch"]
            return True
        if kind == "checkpoint":
            if event["name"] == "last.pt":
                self.state["checkpoint_step"] = event["step"]
        else:
            self.state.update(event)
        if kind == "start":
            self.status = "已啟動"
            if event["step"]:
                self.state["checkpoint_step"] = event["step"]
            validation = event.get("last_validation")
            if validation:
                self.state["last_val_epoch"] = validation["epoch"]
        elif kind == "partition":
            self.status = Path(event["source"]).name
            self.active_shard = self.status
            self.shard_start_step = event["step"] - event["batch"]
            self.shard_batches = None
            self.progress = ""
        elif kind == "validating":
            self.status = "驗證 Y-PSNR / Y-SSIM"
            self.active_shard = self.shard_batches = None
            self.progress = ""
        elif kind == "validation":
            self.status = "驗證完成"
            self.state["last_val_epoch"] = event["epoch"]
        elif kind == "done":
            self.status = "訓練完成"
        return True

    def validation_html(self):
        state = self.state
        freq = state.get("val_epoch_freq")
        if not freq:
            return ""
        earliest = max(state.get("epoch", 1), state.get("last_val_epoch", 0) + 1)
        next_epoch = ((earliest + freq - 1) // freq) * freq
        next_label = f"下一次第 {next_epoch} 輪結束後" if next_epoch <= state["epochs"] else "已無後續排程"
        clips = state.get("val_max_samples")
        limit = f" · 最多 {clips} 段" if clips is not None else ""
        return f"<div>驗證 · 每 {freq} 輪結束後{limit} · {next_label}</div>"

    def epoch_timing_html(self):
        state = self.state
        labels = []
        elapsed = state.get("epoch_elapsed_seconds")
        if elapsed is not None:
            partial = "（自新版開始計時）" if not state.get("epoch_timing_complete", True) else ""
            labels.append(f"本輪已用 {format_duration(elapsed)}{partial}")
        latest = state.get("last_epoch")
        if latest:
            partial = "（部分）" if not latest["complete"] else ""
            labels.append(f"第 {latest['epoch']} 輪耗時 {format_duration(latest['seconds'])}{partial}")
        rate = state.get("steps_per_second")
        batches = state.get("steps_per_epoch")
        if rate and batches:
            labels.append(f"按當前批次速度約 {format_duration(batches / rate)}/輪")
        return f"<div>{' · '.join(labels)}</div>" if labels else ""

    def shard_list_html(self):
        state = self.state
        names = state.get("order", state.get("train_names", []))
        validation = state.get("validation_name")
        row_names = [*names, validation] if validation else names
        if not row_names:
            return ""
        local_cache = bool(state.get("train_cache_names"))
        rows = []
        for name in row_names:
            phase = self.cache_status.get(name)
            if name in self.ready_shards:
                cache = "已載入"
            elif phase in ("copying", "failed", "stopped"):
                cache = {"copying": "載入中", "failed": "載入失敗", "stopped": "載入中斷"}[phase]
            else:
                cache = "未載入" if local_cache else "直接讀取"
            if name == validation:
                training = "驗證資料"
            elif name in self.trained_shards:
                training = "已完成並存檔"
            elif name == self.active_shard:
                training = "訓練中" if self.shard_batches is not None else "等待資料"
            else:
                training = "待訓練"
            rows.append(f"<tr><td>{escape(name)}</td><td>{cache}</td><td>{training}</td></tr>")
        return ("<table><thead><tr><th>分片</th><th>本機快取</th><th>本輪狀態</th></tr>"
                f"</thead><tbody>{''.join(rows)}</tbody></table>")

    def batch_html(self):
        if self.shard_batches is None:
            return ""
        batch, total = self.shard_batches
        percent = min(100, 100 * batch / total) if total else 0
        return f"""<div>目前訓練分片 · {batch:,}/{total:,} batches ({percent:.1f}%)</div>
<progress aria-label="目前訓練分片進度" value="{percent}" max="100" style="width:100%"></progress>"""

    def staging_html(self):
        names = set(self.state.get("train_cache_names", []))
        if not names:
            return ""
        available = f"本次已確認可用的訓練分片 {len(names & self.ready_shards)}/{len(names)}"
        if self.staging is None:
            return f"<div>分片載入 · {available}</div>"

        event = self.staging
        copied, total = event["copied_bytes"], event["total_bytes"]
        elapsed = event["elapsed_seconds"]
        status = event["status"]
        percent = min(100, 100 * copied / total) if total else 0
        label = {"copying": "載入中", "ready": "已搬完", "hit": "快取命中",
                 "stopped": "已中斷", "failed": "載入失敗"}[status]
        speed = copied / elapsed if elapsed and copied else 0
        detail = f" · {speed / 1e6:.1f} MB/s" if speed else ""
        if status == "copying" and speed:
            detail += f" · 約剩 {max(0, total - copied) / speed:.0f} 秒"
        return f"""
<div style="margin-top:10px"><strong>分片載入</strong> · {available}</div>
<div>{escape(event['name'])} · {label} · {copied / 1e9:.2f}/{total / 1e9:.2f} GB
  ({percent:.1f}%){detail}</div>
<progress aria-label="目前分片載入進度" value="{percent}" max="100" style="width:100%"></progress>"""

    def html(self):
        state = self.state
        step = state.get("step", 0)
        total = state.get("total_steps", 0)
        rate = state.get("steps_per_second", 0)
        percent = min(100, 100 * step / total) if total else 0
        hours = max(0, total - step) / rate / 3600 if total and rate else None
        eta = f"{hours:.1f} 小時" if hours is not None else "—"
        precision = "AMP" if state.get("amp") else "FP32"
        shard = state["shard"] + 1 if "shard" in state else "—"
        counts = state.get("model_parameters")
        parameters_html = (f"<div>模型參數 {counts['total']:,} · 可訓練 {counts['trainable']:,}</div>"
                           if counts else "")
        validation = state.get("last_validation", state)
        return f"""
<div style="font:14px ui-monospace,monospace;line-height:1.7;padding:14px;border:1px solid #94a3b8;border-radius:8px">
  <strong>LDRCN · {escape(self.name)} · {precision} · {escape(self.status)}</strong>
  <div>總訓練 · Epoch {state.get('epoch', '—')}/{state.get('epochs', '—')}
    · Shard {shard}/{state.get('shards', '—')}
    · Step {step:,}/{total:,} ({percent:.1f}%)</div>
  <progress aria-label="總訓練進度" value="{percent}" max="100" style="width:100%"></progress>
  <div>Loss {format_metric(state.get('loss'))} · LR {format_metric(state.get('lr'))}
    · {format_metric(rate or None)} step/s · 預估訓練剩餘 {eta}</div>
  <div>DataLoader · {state.get('workers', '—')} workers
    · 等待 {format_metric(state.get('data_wait_ms'))} ms/batch</div>
  {self.epoch_timing_html()}
  {parameters_html}
  <div>Y-PSNR {format_metric(validation.get('psnr_y'))}
    · 最佳 {format_metric(state.get('best_psnr_y'))}
    · Y-SSIM {format_metric(validation.get('ssim_y'), 5)}
    · 最近 checkpoint step {state.get('checkpoint_step', '—')}</div>
  {self.validation_html()}
  {self.batch_html()}
  <pre style="white-space:pre-wrap;margin:6px 0 0">{escape(self.progress)}</pre>
  {self.staging_html()}
  {self.shard_list_html()}
</div>"""


def run_dashboard(command, *, cwd, name):
    from IPython.display import HTML, display

    dashboard = TrainingDashboard(name)
    display_handle = display(HTML(dashboard.html()), display_id=True)
    with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        try:
            for line in process.stdout:
                if dashboard.consume(line):
                    display_handle.update(HTML(dashboard.html()))
                else:
                    print(line, end="", flush=True)
        except KeyboardInterrupt:
            process.terminate()
            dashboard.status = "已中斷"
            display_handle.update(HTML(dashboard.html()))
            raise
        code = process.wait()
    if code:
        dashboard.status = f"訓練停止（代碼 {code}）"
        display_handle.update(HTML(dashboard.html()))
        raise subprocess.CalledProcessError(code, command)
