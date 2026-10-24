import argparse
import json
from pathlib import Path


def prepare_requests(records, tokenizer, plain=False):
    if not isinstance(records, list) or not records:
        raise ValueError("Input must be a nonempty JSON list of requests")

    requests = []
    ids = set()

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each request must be an object")

        request_id = record.get("id")
        prompt = record.get("prompt")
        count = record.get("max_new_tokens")

        if (
            type(request_id) is not int
            or not 0 <= request_id <= 2**63 - 1
            or request_id in ids
        ):
            raise ValueError("Request IDs must be unique nonnegative 64-bit integers")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Request {request_id} needs a nonempty prompt")
        if type(count) is not int or count < 1:
            raise ValueError(f"Request {request_id} needs a positive max_new_tokens")

        if plain:
            tokens = tokenizer.encode(prompt, add_special_tokens=True)
        else:
            tokens = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )

        if not 1 <= len(tokens) <= 512:
            raise ValueError(
                f"Request {request_id} has {len(tokens)} prompt tokens; allowed range is 1..512"
            )
        if len(tokens) + count > 2048:
            raise ValueError(f"Request {request_id} exceeds the 2048-token total limit")

        for token in tokens:
            if type(token) is not int or not 0 <= token < 128256:
                raise ValueError("Tokenizer produced a token outside the selected model vocabulary")

        requests.append({
            "id": request_id,
            "prompt_tokens": tokens,
            "max_new_tokens": count,
        })
        ids.add(request_id)

    return requests


def decode_results(records, tokenizer):
    results = []
    ids = set()

    for record in records:
        request_id = record.get("id")
        tokens = record.get("output_tokens")

        if (
            type(request_id) is not int
            or request_id < 0
            or request_id in ids
        ):
            raise ValueError("Results must have unique nonnegative request IDs")
        if not isinstance(tokens, list):
            raise ValueError(f"Request {request_id} has invalid output tokens")

        for token in tokens:
            if type(token) is not int or not 0 <= token < 128256:
                raise ValueError(f"Request {request_id} has invalid output tokens")

        results.append({
            **record,
            "text": tokenizer.decode(tokens, skip_special_tokens=True),
        })
        ids.add(request_id)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Convert text and token IDs for the inference program."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    for name in ("encode", "decode"):
        command = commands.add_parser(name)
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if name == "encode":
            command.add_argument(
                "--plain",
                action="store_true",
                help="Use plain text instead of the Instruct chat template",
            )

    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    text = args.input.read_text(encoding="utf-8")

    if args.command == "encode":
        result = prepare_requests(json.loads(text), tokenizer, args.plain)
        output = json.dumps(result, indent=2) + "\n"
    else:
        records = []
        for line in text.splitlines():
            if line.strip():
                records.append(json.loads(line))

        result = decode_results(records, tokenizer)
        lines = []
        for row in result:
            lines.append(json.dumps(row, ensure_ascii=False) + "\n")
        output = "".join(lines)

    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(output)


if __name__ == "__main__":
    main()
