#!/usr/bin/env python3
"""
Gate 2 still-frame generator for gbro-collage-broll, for environments without
Codex's built-in image_gen. Uses the Gemini API (same GEMINI_API_KEY as video).

Single:  python generate_image.py --prompt-file p.txt --output out.png
Batch:   python generate_image.py --batch image-jobs.json
         (JSON list of {"prompt" | "prompt_file", "output", "aspect_ratio"?, "model"?})
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from google import genai
from google.genai import types

DEFAULT_MODEL = "gemini-2.5-flash-image"


def generate_image(prompt, output, api_key, model=DEFAULT_MODEL, aspect_ratio="9:16"):
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio=aspect_ratio),
        ),
    )
    for cand in resp.candidates or []:
        for part in (cand.content.parts if cand.content else []) or []:
            if part.inline_data and part.inline_data.data:
                parent = os.path.dirname(output)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(output, "wb") as f:
                    f.write(part.inline_data.data)
                print(f"Saved: {output}")
                return output
    raise RuntimeError(f"No image returned for {output}. Response: {resp}")


def run_job(job, api_key, default_model):
    prompt = job.get("prompt")
    if not prompt and job.get("prompt_file"):
        with open(job["prompt_file"], encoding="utf-8") as f:
            prompt = f.read()
    try:
        generate_image(prompt, job["output"], api_key,
                       model=job.get("model", default_model),
                       aspect_ratio=job.get("aspect_ratio", "9:16"))
        return job["output"], "SUCCESS", None
    except Exception as e:  # noqa: BLE001
        return job.get("output"), "FAILED", str(e)


def main():
    ap = argparse.ArgumentParser(description="Generate collage still frames with Gemini image models.")
    ap.add_argument("--prompt", help="Prompt text")
    ap.add_argument("--prompt-file", help="Read prompt from a UTF-8 text file")
    ap.add_argument("--output", help="Output PNG path")
    ap.add_argument("--aspect-ratio", default="9:16")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch", help="JSON list of jobs")
    ap.add_argument("--concurrency", type=int, default=3)
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("Error: GEMINI_API_KEY is not set.")

    if args.batch:
        with open(args.batch, encoding="utf-8") as f:
            jobs = json.load(f)
    else:
        if not args.output or not (args.prompt or args.prompt_file):
            ap.error("need --output and --prompt/--prompt-file (or --batch)")
        jobs = [{"prompt": args.prompt, "prompt_file": args.prompt_file,
                 "output": args.output, "aspect_ratio": args.aspect_ratio}]

    failed = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for fut in as_completed([ex.submit(run_job, j, api_key, args.model) for j in jobs]):
            out, status, err = fut.result()
            print(f"[{status}] {out}" + (f" -> {err}" if err else ""))
            failed += status == "FAILED"
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
