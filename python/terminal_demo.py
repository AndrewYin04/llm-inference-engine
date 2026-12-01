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
    {"id": 1, "prompt": "Define a mutex in one short sentence."},
    {"id": 2, "prompt": "Give ten practical tips for writing multithreaded C++ programs. Use a numbered list."},
    {"id": 3, "prompt": "Name three benefits of continuous batching. Be brief."},
    {"id": 4, "prompt": "Explain prefill and decode during transformer inference in two short paragraphs."},
    {"id": 5, "prompt": "What is a race condition? Answer in one sentence."},
    {"id": 6, "prompt": "Walk through a producer-consumer queue in C++ in five numbered steps."},
    {"id": 7, "prompt": "Name two reasons to use a thread pool. Be brief."},
    {"id": 8, "prompt": "Explain how the KV cache helps transformer inference in two short paragraphs."},
    {"id": 9, "prompt": "What does CPU stand for? Give only the full name."},
    {"id": 10, "prompt": "Describe how to debug a deadlock in a multithreaded C++ program. Give eight numbered steps, "
                          "with a short explanation of what to check at each step."},
    {"id": 11, "prompt": "Define memory bandwidth in one sentence."},
    {"id": 12, "prompt": "Compare fixed and continuous batching for LLM inference in three paragraphs. Explain how "
                          "each admits requests, what happens when a short request finishes, and how this affects waiting time."},
    {"id": 13, "prompt": "Name two CPU synchronization primitives. No explanation."},
    {"id": 14, "prompt": "Give six examples of performance problems in parallel programs. For each example, describe "
                          "the symptom and one way to investigate it."},
    {"id": 15, "prompt": "What does a GPU kernel do? Answer in one short sentence."},
    {"id": 16, "prompt": "A team is benchmarking an inference engine with short and long requests. Explain how to make "
                          "the comparison fair in three paragraphs. Cover warmup, identical inputs, repeated runs, "
                          "throughput, and time to first token."},
]


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def display(config, request, result=None, message="Waiting for result"):
    size = shutil.get_terminal_size((80, 24))
    width = max(20, size.columns - 2)
    lines = [f"Request {request['id']} | {config['policy']} | {config['batch_size']} active slots"]
    lines.append(request["prompt"])
    lines.extend(["", message])
    if result is not None:
        if result["finish_reason"] is not None:
            lines.extend([
                f"Queue {result['queue_ms']:.1f} ms | First token {result['ttft_ms']:.1f} ms",
                f"Finished {result['finished_at_ms']:.1f} ms after run start",
            ])
        lines.extend([f"{len(result['output_tokens'])} / {request['max_new_tokens']} tokens | "
                      + (result["finish_reason"] or "streaming"), "Answer"])
    lines = [part for line in lines for part in (textwrap.wrap(line, width) or [""])]
    if result is not None:
        answer = []
        for paragraph in result["text"].splitlines():
            answer.extend(textwrap.wrap(paragraph, width) or [""])
        footer = textwrap.wrap(f"Full text: answer-{request['id']}.json", width)
        available = max(1, size.lines - len(lines) - len(footer) - 2)
        if len(answer) > available:
            answer = answer[-available:]
        lines.extend(answer)
        lines.extend([""] + footer)
    print("\033[H" + "\033[K\n".join(lines) + "\033[J", end="", flush=True)


def view(directory, index):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    prompts = {request["id"]: request for request in config["prompts"]}
    request = config["prompts"][index]
    display(config, request, message="Press Enter here to start all 16 requests" if index == 0 else "Waiting for start")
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
        request = prompts[status["panes"][index]]
        path = directory / f"answer-{request['id']}.json"
        result = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        state = (status["status"], request["id"], len(result["output_tokens"]) if result else 0,
                 result["finish_reason"] if result else None, shutil.get_terminal_size())
        if state != shown:
            message = "Waiting for result"
            if result:
                message = "Answer complete" if result["finish_reason"] else "Generating"
            if status["status"] == "waiting":
                message = "Waiting for start"
            elif status["status"] == "running" and not result:
                message = "Waiting for first token (includes loading and warmup)"
            elif status["status"] == "failed":
                message = "Run failed: " + status["error"]
            display(config, request, result, message)
            shown = state
        if status["status"] in ("completed", "failed"):
            print("\nCtrl-b, then d to leave the panes", end="", flush=True)
            input()
            return
        time.sleep(0.05)


def scheduler_view(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    colors = {"queued": 33, "servicing": 36, "done": 32, "failed": 31}
    shown = None
    (directory / "ready-4").touch()
    while True:
        status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
        size = shutil.get_terminal_size((160, 15))
        states = [status["requests"][str(request["id"])] for request in config["prompts"]]
        counts = []
        for request in config["prompts"]:
            path = directory / f"answer-{request['id']}.json"
            counts.append(len(json.loads(path.read_text(encoding="utf-8"))["output_tokens"]) if path.exists() else 0)
        state = (status["status"], states, counts, size)
        if state != shown:
            width = max(1, (size.columns - 11) // 4)
            row_count = (len(config["prompts"]) + 3) // 4
            spacer = size.lines >= 4 * row_count + 1
            prompt_rows = max(0, min(2, (size.lines - 1 - row_count * int(spacer)) // row_count - 2))
            summary = (f"{config['policy']} | {states.count('servicing')}/{config['batch_size']} servicing | "
                       f"{states.count('queued')} queued | {states.count('done')} done")
            if status["status"] == "waiting":
                summary += " | Press Enter in the top-left pane"
            elif status["status"] == "failed":
                summary += " | Run failed"
            columns = []
            for request, phase, count in zip(config["prompts"], states, counts):
                label = f"[{phase.upper()}] R{request['id']}"
                heading = f"\033[1;{colors[phase]}m{label[:width].ljust(width)}\033[0m"
                prompt = textwrap.wrap(request["prompt"], width, max_lines=prompt_rows,
                                       placeholder="." * min(3, width)) if prompt_rows else []
                limit = request["max_new_tokens"]
                bar_width = max(1, width - len(f"{limit}/{limit} tokens") - 3)
                filled = min(bar_width, max(1, count * bar_width // limit)) if count else 0
                bar = "█" * filled + "░" * (bar_width - filled)
                progress = f"[{bar}] {count}/{limit} tokens"[:width].ljust(width)
                progress = f"\033[1;{colors[phase]}m{progress}\033[0m"
                columns.append([heading] + [line.ljust(width) for line in prompt]
                               + [" " * width] * (prompt_rows - len(prompt)) + [progress])
            lines = [summary[:max(1, size.columns - 2)]] + ([""] if spacer else [])
            for first in range(0, len(columns), 4):
                if first and spacer:
                    lines.append("")
                lines.extend(" | ".join(column[row] for column in columns[first:first + 4])
                             for row in range(2 + prompt_rows))
            print("\033[H" + "\033[K\n".join(lines) + "\033[J", end="", flush=True)
            shown = state
        if status["status"] in ("completed", "failed"):
            input()
            return
        time.sleep(0.05)


def run(args):
    if not shutil.which("tmux"):
        raise ValueError("tmux is not on PATH; install it or add its directory to PATH")
    model = args.model.resolve()
    engine = args.engine.resolve()
    if not model.is_dir():
        raise ValueError(f"Model directory does not exist: {model}")
    if not engine.is_file() or not os.access(engine, os.X_OK):
        raise ValueError(f"Engine is not executable: {engine}")
    if args.out.exists():
        raise ValueError("Output directory already exists; choose a new --out path")
    prompts = json.loads(args.prompts.read_text(encoding="utf-8")) if args.prompts else PROMPTS
    if not isinstance(prompts, list) or len(prompts) != 16:
        raise ValueError("The demo needs exactly 16 prompts")
    if any(not isinstance(request, dict) for request in prompts):
        raise ValueError("Each prompt must be an object")
    prompts = [dict(request, max_new_tokens=args.max_new_tokens) for request in prompts]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    requests = prepare_requests(prompts, tokenizer)
    directory = args.out.resolve()
    directory.mkdir(parents=True)
    socket = f"inference-video-{os.getpid()}-{time.time_ns()}"
    command = [str(engine), "--model", str(model), "--input", str(directory / "requests.json"),
               "--output", str(directory / "engine.jsonl"), "--stream", str(directory / "tokens.jsonl"), "--policy", args.policy,
               "--batch-size", str(args.batch_size), "--preset", args.preset, "--warmup"]
    config = {"policy": args.policy, "batch_size": args.batch_size, "preset": args.preset,
              "prompts": prompts, "socket": socket, "command": command}
    save(directory / "config.json", config)
    save(directory / "requests.json", requests)
    request_ids = [request["id"] for request in prompts]
    panes = request_ids[:4]
    states = {str(request["id"]): "queued" for request in prompts}
    save(directory / "status.json", {"status": "waiting", "requests": states, "panes": panes})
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
            control("select-pane", "-t", pane, "-T", f"Live {index + 1} | {args.policy}")
            control("select-layout", "-t", "demo:0", "tiled")
        pane_command = shlex.join([sys.executable, str(Path(__file__).resolve()), "_scheduler", str(directory)])
        pane = control("split-window", "-d", "-f", "-v", "-l", "15", "-P", "-F", "#{pane_id}",
                       "-t", "demo:0", pane_command)
        control("select-pane", "-t", pane, "-T", "Scheduler")
        control("select-pane", "-t", first_pane)
        print(f"Results: {directory}")
        print(f"Attach: tmux -L {socket} attach -t demo", flush=True)
        if not args.no_attach:
            client = subprocess.Popen(tmux + ["attach-session", "-t", "demo"], env=environment)
        while not (directory / "start").exists() or any(not (directory / f"ready-{i}").exists() for i in range(5)):
            if client is not None and client.poll() is not None:
                raise RuntimeError("Terminal detached before starting")
            if "1" in control("list-panes", "-t", "demo:0", "-F", "#{pane_dead}").splitlines():
                raise RuntimeError("A terminal closed before the run started")
            time.sleep(0.1)
        save(directory / "status.json", {"status": "running", "requests": states, "panes": panes})
        with (directory / "engine.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            output = directory / "engine.jsonl"
            tokens_path = directory / "tokens.jsonl"
            while not (output.exists() and tokens_path.exists()) and process.poll() is None:
                time.sleep(0.02)
            completed = set()
            tokens = {request["id"]: [] for request in prompts}
            final_tokens = {}
            if output.exists() and tokens_path.exists():
                with output.open(encoding="utf-8") as stream, tokens_path.open(encoding="utf-8") as events:
                    while True:
                        ended = process.poll() is not None
                        changed = set()
                        admitted = []
                        status_changed = False
                        for event in read_records(events):
                            request_id = event["id"]
                            if request_id not in tokens:
                                raise RuntimeError("Engine streamed an unexpected request ID")
                            if "token" in event:
                                tokens[request_id].append(event["token"])
                                changed.add(request_id)
                            elif event.get("event") == "admitted":
                                admitted.append(request_id)
                                status_changed = True
                            else:
                                raise RuntimeError("Engine streamed an unexpected event")
                            if request_id not in completed and states[str(request_id)] != "servicing":
                                states[str(request_id)] = "servicing"
                                if request_id not in admitted:
                                    admitted.append(request_id)
                                status_changed = True
                        for result in read_records(stream):
                            request_id = result["id"]
                            if request_id in completed or request_id not in tokens:
                                raise RuntimeError("Engine returned an unexpected request ID")
                            result["text"] = tokenizer.decode(result["output_tokens"], skip_special_tokens=True,
                                                              clean_up_tokenization_spaces=False)
                            save(directory / f"answer-{request_id}.json", result)
                            completed.add(request_id)
                            final_tokens[request_id] = result["output_tokens"]
                            states[str(request_id)] = "done"
                            status_changed = True
                        for request_id in changed - completed:
                            text = tokenizer.decode(tokens[request_id], skip_special_tokens=True,
                                                    clean_up_tokenization_spaces=False).rstrip("\ufffd")
                            save(directory / f"answer-{request_id}.json",
                                 {"id": request_id, "output_tokens": tokens[request_id], "text": text, "finish_reason": None})
                        if status_changed:
                            for request_id in admitted:
                                if request_id in panes:
                                    continue
                                available = [i for i, shown_id in enumerate(panes) if states[str(shown_id)] != "servicing"]
                                if available:
                                    slot = min(available, key=lambda i: request_ids.index(panes[i]))
                                    panes[slot] = request_id
                            save(directory / "status.json", {"status": "running", "requests": states, "panes": panes})
                        if ended:
                            if stream.read().strip() or events.read().strip():
                                raise RuntimeError("Engine left an incomplete result")
                            break
                        time.sleep(0.02)
            code = process.wait()
            if code != 0:
                raise RuntimeError(f"Engine exited with code {code}; see engine.log")
            if len(completed) != len(prompts):
                raise RuntimeError(f"Engine returned {len(completed)} of {len(prompts)} answers; see engine.log")
            if tokens != final_tokens:
                raise RuntimeError("Streamed tokens do not match the completed answers")
        save(directory / "status.json", {"status": "completed", "requests": states, "panes": panes})
        success = True
    except (Exception, KeyboardInterrupt) as error:
        states = {request_id: "done" if phase == "done" else "failed" for request_id, phase in states.items()}
        save(directory / "status.json", {"status": "failed", "error": str(error) or "Interrupted",
                                         "requests": states, "panes": panes})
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


def read_records(stream):
    while True:
        position = stream.tell()
        line = stream.readline()
        if not line.endswith("\n"):
            stream.seek(position)
            return
        if line.strip():
            yield json.loads(line)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "_view":
        view(Path(sys.argv[2]), int(sys.argv[3]))
        return 0
    if len(sys.argv) == 3 and sys.argv[1] == "_scheduler":
        scheduler_view(Path(sys.argv[2]))
        return 0
    parser = argparse.ArgumentParser(description="Show 16 inference requests across four live tmux panes.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=Path("build/inference"))
    parser.add_argument("--policy", choices=("fixed", "continuous"), default="fixed")
    parser.add_argument("--batch-size", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--preset", choices=("baseline", "optimized"), default="baseline")
    parser.add_argument("--prompts", type=Path, help="JSON file with 16 id and prompt records")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Common output-token limit for all 16 prompts")
    parser.add_argument("--out", type=Path, default=Path("results") / datetime.now().strftime("video-%Y%m%d-%H%M%S"))
    parser.add_argument("--no-attach", action="store_true", help="Start the panes without attaching this terminal")
    args = parser.parse_args()
    try:
        return run(args)
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
