import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import select
import shlex
import shutil
import subprocess
import sys
import textwrap
import time

from tokenizer import prepare_requests


PROMPTS = [
    {"id": 1, "prompt": "Define a mutex in one short sentence.", "max_new_tokens": 24},
    {"id": 2, "prompt": "Give ten practical tips for writing multithreaded C++ programs. Use a numbered list.", "max_new_tokens": 256},
    {"id": 3, "prompt": "Name three benefits of continuous batching. Be brief.", "max_new_tokens": 64},
    {"id": 4, "prompt": "Explain prefill and decode in two short paragraphs.", "max_new_tokens": 160},
]


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def display(config, request, result=None, message="Waiting for result"):
    size = shutil.get_terminal_size((80, 24))
    width = max(20, size.columns - 2)
    lines = [f"Request {request['id']} | {config['policy']} | {config['batch_size']} active slots", ""]
    lines.extend(textwrap.wrap(request["prompt"], width))
    lines.extend(["", message])
    if result is not None:
        lines.extend([
            f"Queue {result['queue_ms']:.1f} ms | First token {result['ttft_ms']:.1f} ms",
            f"Finished {result['finished_at_ms']:.1f} ms after run start",
            f"{len(result['output_tokens'])} output tokens | {result['finish_reason']}",
            "", "Answer",
        ])
        answer = []
        for paragraph in result["text"].splitlines():
            answer.extend(textwrap.wrap(paragraph, width) or [""])
        available = max(1, size.lines - len(lines) - 2)
        if len(answer) > available:
            answer = answer[:max(0, available - 1)] + [f"... full answer in answer-{request['id']}.json"]
        lines.extend(answer)
    print("\033[2J\033[H" + "\n".join(lines), end="\n", flush=True)


def view(directory, index):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    request = config["prompts"][index]
    display(config, request, message="Press Enter here to start all four requests" if index == 0 else "Waiting for start")
    (directory / f"ready-{index}").touch()
    if index == 0:
        while True:
            status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
            if status["status"] == "failed":
                break
            if select.select([sys.stdin], [], [], 0.1)[0]:
                if not sys.stdin.readline():
                    return
                (directory / "start").touch()
                break
    shown = None
    while True:
        status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
        path = directory / f"answer-{request['id']}.json"
        result = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        state = (status["status"], result is not None)
        if state != shown:
            message = "Answer complete" if result else "Waiting for result"
            if status["status"] == "waiting":
                message = "Waiting for start"
            elif status["status"] == "running" and not result:
                message = "Waiting for result (includes model loading and warmup)"
            elif status["status"] == "failed":
                message = "Run failed: " + status["error"]
            display(config, request, result, message)
            shown = state
        if status["status"] in ("completed", "failed"):
            print("\nCtrl-b, then d to leave the panes", flush=True)
            input()
            return
        time.sleep(0.05)


def run(args):
    if not shutil.which("tmux"):
        raise ValueError("tmux is required; run this inside your Vista GPU allocation")
    model = args.model.resolve()
    engine = args.engine.resolve()
    if not model.is_dir():
        raise ValueError(f"Model directory does not exist: {model}")
    if not engine.is_file() or not os.access(engine, os.X_OK):
        raise ValueError(f"Engine is not executable: {engine}")
    if args.out.exists():
        raise ValueError("Output directory already exists; choose a new --out path")
    prompts = json.loads(args.prompts.read_text(encoding="utf-8")) if args.prompts else PROMPTS
    if not isinstance(prompts, list) or len(prompts) != 4:
        raise ValueError("The demo needs exactly four prompts")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    requests = prepare_requests(prompts, tokenizer)
    directory = args.out.resolve()
    directory.mkdir(parents=True)
    socket = f"inference-video-{os.getpid()}-{time.time_ns()}"
    command = [str(engine), "--model", str(model), "--input", str(directory / "requests.json"),
               "--output", str(directory / "engine.jsonl"), "--policy", args.policy,
               "--batch-size", str(args.batch_size), "--preset", args.preset, "--warmup"]
    config = {"policy": args.policy, "batch_size": args.batch_size, "preset": args.preset,
              "prompts": prompts, "socket": socket, "command": command}
    save(directory / "config.json", config)
    save(directory / "requests.json", requests)
    save(directory / "status.json", {"status": "waiting"})
    environment = dict(os.environ)
    environment.pop("TMUX", None)
    tmux = ["tmux", "-L", socket, "-f", "/dev/null"]
    client = None
    process = None
    success = False

    def control(*parts):
        return subprocess.check_output(tmux + list(parts), text=True, env=environment).strip()

    try:
        size = shutil.get_terminal_size((160, 50))
        for index in range(4):
            pane_command = shlex.join([sys.executable, str(Path(__file__).resolve()), "_view", str(directory), str(index)])
            if index == 0:
                pane = control("new-session", "-d", "-P", "-F", "#{pane_id}", "-s", "demo", "-n", args.policy,
                               "-x", str(size.columns), "-y", str(size.lines), pane_command)
                first_pane = pane
                control("set-window-option", "-t", "demo:0", "remain-on-exit", "on")
                control("set-window-option", "-t", "demo:0", "pane-border-status", "top")
                control("set-window-option", "-t", "demo:0", "pane-border-format", " #{pane_title} ")
                control("set-option", "-t", "demo", "status", "off")
            else:
                pane = control("split-window", "-d", "-P", "-F", "#{pane_id}", "-t", pane, pane_command)
            control("select-pane", "-t", pane, "-T", f"Request {prompts[index]['id']} | {args.policy}")
            control("select-layout", "-t", "demo:0", "tiled")
        control("select-pane", "-t", first_pane)
        print(f"Results: {directory}")
        print(f"Attach: tmux -L {socket} attach -t demo", flush=True)
        if args.batch_size == 4:
            print("Four slots admit all four requests at once; use two slots to demonstrate refilling.", flush=True)
        if not args.no_attach:
            client = subprocess.Popen(tmux + ["attach-session", "-t", "demo"], env=environment)
        while not (directory / "start").exists() or any(not (directory / f"ready-{i}").exists() for i in range(4)):
            if client is not None and client.poll() is not None:
                raise RuntimeError("Terminal detached before starting")
            if "1" in control("list-panes", "-t", "demo:0", "-F", "#{pane_dead}").splitlines():
                raise RuntimeError("A terminal closed before the run started")
            time.sleep(0.1)
        save(directory / "status.json", {"status": "running"})
        with (directory / "engine.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            output = directory / "engine.jsonl"
            while not output.exists() and process.poll() is None:
                time.sleep(0.02)
            completed = set()
            if output.exists():
                with output.open(encoding="utf-8") as stream:
                    pending = ""
                    while True:
                        ended = process.poll() is not None
                        pending += stream.read()
                        while "\n" in pending:
                            line, pending = pending.split("\n", 1)
                            if not line.strip():
                                continue
                            result = json.loads(line)
                            request_id = result["id"]
                            if request_id in completed or request_id not in {request["id"] for request in prompts}:
                                raise RuntimeError("Engine returned an unexpected request ID")
                            result["text"] = tokenizer.decode(result["output_tokens"], skip_special_tokens=True)
                            save(directory / f"answer-{request_id}.json", result)
                            completed.add(request_id)
                        if ended:
                            if pending.strip():
                                raise RuntimeError("Engine left an incomplete result")
                            break
                        time.sleep(0.02)
            code = process.wait()
            if code != 0:
                raise RuntimeError(f"Engine exited with code {code}; see engine.log")
            if len(completed) != 4:
                raise RuntimeError(f"Engine returned {len(completed)} of four answers; see engine.log")
        save(directory / "status.json", {"status": "completed"})
        success = True
    except (Exception, KeyboardInterrupt) as error:
        save(directory / "status.json", {"status": "failed", "error": str(error) or "Interrupted"})
        print(str(error) or "Interrupted", file=sys.stderr)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if client is not None and client.poll() is None:
            client.wait()
        print(f"Close these panes: tmux -L {socket} kill-server", flush=True)
    return 0 if success else 1


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "_view":
        view(Path(sys.argv[2]), int(sys.argv[3]))
        return 0
    parser = argparse.ArgumentParser(description="Show four live inference requests in a 2x2 tmux layout.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=Path("build/inference"))
    parser.add_argument("--policy", choices=("fixed", "continuous"), default="fixed")
    parser.add_argument("--batch-size", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--preset", choices=("baseline", "optimized"), default="baseline")
    parser.add_argument("--prompts", type=Path, help="JSON file with four id, prompt, and max_new_tokens records")
    parser.add_argument("--out", type=Path, default=Path("results") / datetime.now().strftime("video-%Y%m%d-%H%M%S"))
    parser.add_argument("--no-attach", action="store_true", help="Start the panes without attaching this terminal")
    args = parser.parse_args()
    try:
        return run(args)
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
