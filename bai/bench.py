import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import psutil

parser = argparse.ArgumentParser(
    description="Single-session CUDA text probe with process and UMA monitoring"
)
parser.add_argument("dense", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--port", type=int, default=21216)
parser.add_argument("--output-tokens", type=int, choices=(64, 256), default=256)
args = parser.parse_args()
port = args.port
out = args.out
out.mkdir(exist_ok=False)
with socket.socket() as check:
    check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    check.bind(("127.0.0.1", port))
url = "http://127.0.0.1:" + str(port)
binary = Path(__file__).resolve().parents[1] / "bai-ds4-server"
cmd = [
    str(binary),
    "--cuda",
    "-m",
    str(args.dense.resolve()),
    "--ctx",
    "8192",
    "--port",
    str(port),
]
print(cmd, flush=True)


def mem():
    m = {
        x.split(":")[0]: int(x.split()[1]) / 1048576
        for x in Path("/proc/meminfo").read_text().splitlines()
        if x.startswith(("MemAvailable:", "MemTotal:", "SwapFree:"))
    }
    return [round(x, 4) for x in (m["MemTotal"], m["MemAvailable"], m["SwapFree"])]


def now():
    return round(time.monotonic() - start, 3)


start = time.monotonic()
idle = mem()
if idle[1] < 100:
    raise RuntimeError("Expected at least 100 GiB available before loading")
p = psutil.Popen(
    cmd,
    stdout=open(out / "engine.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
phase = "load"


def kill(sig=signal.SIGTERM):
    try:
        os.killpg(p.pid, sig)
    except ProcessLookupError:
        pass


def gpu_monitor():
    with (out / "power.jsonl").open("w") as f:
        while p.poll() is None:
            before = now()
            line = subprocess.getoutput(
                "nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used,clocks.sm,temperature.gpu,pstate,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,power.draw.instant,clocks_event_reasons.hw_power_brake_slowdown --format=csv,noheader,nounits"
            )
            print(
                json.dumps(
                    dict(t=now(), before=before, phase=phase, gpu=line.split(", "))
                ),
                file=f,
                flush=True,
            )
            time.sleep(0.55)


threading.Thread(target=gpu_monitor, daemon=True).start()


def monitor():
    with (out / "metrics.jsonl").open("w") as f:
        while p.poll() is None:
            rss = hwm = read = 0
            try:
                for q in [p] + p.children(recursive=True):
                    d = Path("/proc") / str(q.pid)
                    status = (d / "status").read_text().splitlines()
                    rss += sum(
                        int(l.split()[1]) for l in status if l.startswith("VmRSS:")
                    )
                    hwm += sum(
                        int(l.split()[1]) for l in status if l.startswith("VmHWM:")
                    )
                    read += q.io_counters().read_bytes
            except (OSError, psutil.Error):
                pass
            m = mem()
            print(
                json.dumps(
                    dict(
                        t=now(),
                        phase=phase,
                        idle=idle,
                        mem=m,
                        rss=rss / 1048576,
                        hwm=hwm / 1048576,
                        read=read / 2**30,
                    )
                ),
                file=f,
                flush=True,
            )
            if m[1] < 12:
                print("low memory guard", m, flush=True)
                kill(signal.SIGKILL)
                return
            time.sleep(0.55)


threading.Thread(target=monitor, daemon=True).start()
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get(path):
    with http.open(url + path, timeout=3) as r:
        return json.load(r)


def stop(*a):
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, stop)
try:
    while now() < 1200:
        if p.poll() is not None:
            raise RuntimeError(p.returncode)
        try:
            if get("/v1/models")["data"]:
                break
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(1)
    else:
        raise TimeoutError()
    print("ready", now(), get("/v1/models")["data"][0]["id"], mem(), flush=True)
    phase = "ready"
    time.sleep(3)

    def ask(label, prompt, limit):
        global phase
        phase = label
        data = dict(
            model=get("/v1/models")["data"][0]["id"],
            messages=[dict(role="user", content=prompt)],
            stream=True,
            stream_options={"include_usage": True},
            max_tokens=limit,
            temperature=0,
            reasoning_effort="none",
            chat_template_kwargs={"enable_thinking": False},
        )
        req = urllib.request.Request(
            url + "/v1/chat/completions",
            data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json"},
        )
        body = ""
        stamp = []
        usage = None
        done = False
        begin = time.monotonic()
        with http.open(req, timeout=900) as r:
            for line in r:
                if not line.startswith(b"data:"):
                    continue
                if line[5:].strip() == b"[DONE]":
                    done = True
                    break
                event = json.loads(line[5:])
                for choice in event.get("choices", []):
                    delta = choice["delta"]
                    chunk = delta.get("content") or delta.get("reasoning_content")
                    if chunk:
                        stamp.append(time.monotonic() - begin)
                        body += chunk
                if event.get("usage"):
                    usage = event["usage"]
        end = time.monotonic() - begin
        if not (done and stamp and usage):
            raise RuntimeError("incomplete response")
        t = usage["completion_tokens"]
        print(
            json.dumps(
                dict(
                    label=label,
                    usage=usage,
                    ttft=stamp[0],
                    wall=end,
                    tps=(t - 1) / (end - stamp[0]),
                    input=hashlib.sha256(prompt.encode()).hexdigest(),
                    sha=hashlib.sha256(body.encode()).hexdigest(),
                    sample=body[:120],
                    frames=len(stamp),
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )
        if label.startswith("long") and (
            usage["prompt_tokens"] != 3000
            or usage["prompt_tokens_details"]["cached_tokens"] != 0
        ):
            raise ValueError("expected exactly 3000 cold prompt tokens")
        return body

    if "42" != ask("smoke", "只回答一个数字：17加25等于多少？", 12):
        raise ValueError("wrong answer")
    alphabet = "天地玄黄宇宙洪荒日月盈昃辰宿列张寒来暑往秋收冬藏山川草木江河湖海"
    seed = 3043
    text = ""
    for i in range(3008):
        seed ^= (seed << 13) & 0xFFFFFFFF
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xFFFFFFFF
        text += alphabet[seed % len(alphabet)]
    for i in range(1, 3):
        ask("long" + str(i), str(i) + "20261217\n" + text, args.output_tokens)
    ask("short", "请介绍一下中国的四大发明，逐项解释它们各自的用途。", 64)

finally:
    phase = "shutdown"
    kill()
    try:
        p.wait(90)
    except subprocess.TimeoutExpired:
        kill(signal.SIGKILL)
        p.wait()
