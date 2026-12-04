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
        self.staging = ""
        self.status = "啟動中"

    def consume(self, line):
        if line.startswith("PROGRESS\t"):
            self.progress = line.split("\t", 1)[1].strip()
            return True
        if line.startswith(("STAGING ", "STAGED ", "CACHE HIT ")):
            self.staging = line.strip()
            return True
        if not line.startswith("{"):
            return False
        try:
            event = json.loads(line)
        except ValueError:
            return False
        kind = event.get("event")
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
  <progress value="{percent}" max="100" style="width:100%"></progress>
  <div>Loss {format_metric(state.get('loss'))} · LR {format_metric(state.get('lr'))}
    · {format_metric(rate or None)} step/s · 批次剩餘估算 {eta}</div>
  <div>Y-PSNR {format_metric(state.get('psnr_y'))}
    · 最佳 {format_metric(state.get('best_psnr_y'))}
    · 最近 checkpoint step {state.get('checkpoint_step', '—')}</div>
  <div>{escape(self.staging)}</div>
  <pre style="white-space:pre-wrap;margin:6px 0 0">{escape(self.progress)}</pre>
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
