"""Single updating Colab panel for the LDRCN trainer subprocess."""

from html import escape
import json
from pathlib import Path
import subprocess


def format_metric(value, digits=4):
    return f"{value:.{digits}g}" if value is not None else "—"


class TrainingDashboard:
    def __init__(self, name):
        self.name = name
        self.state = {}
        self.progress = ""
        self.staging = None
        self.ready_shards = set()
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
            if event["status"] in ("ready", "hit"):
                self.ready_shards.add(event["name"])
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
        elif kind == "partition":
            self.status = Path(event["source"]).name
            self.progress = ""
        elif kind == "validating":
            self.status = "驗證 Y-PSNR"
            self.progress = ""
        elif kind == "done":
            self.status = "訓練完成"
        return True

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
        return f"""
<div style="font:14px ui-monospace,monospace;line-height:1.7;padding:14px;border:1px solid #94a3b8;border-radius:8px">
  <strong>LDRCN · {escape(self.name)} · {precision} · {escape(self.status)}</strong>
  <div>Epoch {state.get('epoch', '—')}/{state.get('epochs', '—')}
    · Shard {shard}/{state.get('shards', '—')}
    · Step {step:,}/{total:,} ({percent:.1f}%)</div>
  <progress aria-label="總訓練進度" value="{percent}" max="100" style="width:100%"></progress>
  <div>Loss {format_metric(state.get('loss'))} · LR {format_metric(state.get('lr'))}
    · {format_metric(rate or None)} step/s · 批次剩餘估算 {eta}</div>
  <div>DataLoader 等待 {format_metric(state.get('data_wait_ms'))} ms/batch</div>
  <div>Y-PSNR {format_metric(state.get('psnr_y'))}
    · 最佳 {format_metric(state.get('best_psnr_y'))}
    · 最近 checkpoint step {state.get('checkpoint_step', '—')}</div>
  <pre style="white-space:pre-wrap;margin:6px 0 0">{escape(self.progress)}</pre>
  {self.staging_html()}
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
