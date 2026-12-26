# CogniKernel README demo

The Remotion composition starts with a developer closing their laptop halfway
through a migration PR. The first conversation is excerpted from a
[live Claude Code run](src/live-handoff.json). The blank chat and laptop are
illustrative. CogniKernel's shared project memory is then shown through an
[actual MCP call from a fresh Codex app-server thread](src/codex-handoff.json)
on the same commit and disposable store. The Codex panel displays the returned
context from that call, which runs without a model inference turn.

The final scenes show four real Codex workers on a disposable copy of
CogniKernel's source and two existing tests. Two workers read the same note.
A third runs the [populated-store upgrade test](../../tests/reliability/test_migration_023.py)
and a fourth runs the [fresh schema test](../../tests/unit/storage/test_migrations.py).
CogniKernel attaches each observed pytest result to its own test claim.
A trial patch that skips copying existing rows fails the upgrade test
while the fresh schema test still passes.

The recorder captured the commands, their exit codes and output, and each
worker's submitted claim. Those records were adapted to rollout JSONL and
replayed into a disposable CogniKernel store. The animation reconstructs the
sequence and reads its evidence counts from the [audit and worker
output](src/swarm-run.json).

Run from this directory with Node.js, npm, and FFmpeg.

```sh
npm ci
npm run studio
```

To regenerate the checked-in movie, poster, and animated preview:

```sh
npm run render
npm run poster
npm run preview
```

The full movie is 72 seconds at 1600 × 900 with voiceover and open captions.
The silent README preview shows the closed laptop and fresh chat, the
Claude-to-Codex handoff, and the swarm audit. Readers with reduced motion enabled get the poster in
renderers that support the media preference.

The [narration text and timings](src/narration.json) drive the on-screen
captions. The bundled track uses the `af_heart` voice from
[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), run locally with
[Kokoro ONNX](https://github.com/thewh1teagle/kokoro-onnx).
Install `kokoro-onnx==0.6.1` in a separate Python environment and download
`kokoro-v1.0.int8.onnx` and `voices-v1.0.bin` from the
[model release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1).
Then run `python record_narration.py --models <model-directory>` here with
FFmpeg on your path to regenerate `public/narration.mp3`.

The assets are written to [site/assets](../assets/). Remotion and its
[license](https://www.remotion.dev/docs/license/faq) apply to the optional
rendering toolchain. The CogniKernel Python package does not depend on it.

## Record the live handoff

From the repository root, start a local Anthropic-compatible inference
server on `127.0.0.1:18783` with the model alias `local-handoff` and key
`local-demo`. This recording used
[llama.cpp](https://huggingface.co/blog/ggml-org/anthropic-messages-api-in-llamacpp)
with [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF).
Run `python site/demo/live_handoff.py record site/demo/src/live-handoff.json`
with Claude Code installed. The recorder uses a disposable profile and
store, observes the actual startup hook, and runs CogniKernel's normal
queue worker after the first session exits.

The cross-platform pickup uses a new Codex app-server thread with the local
CogniKernel MCP server configured for the same store. With Codex installed,
run `python site/demo/codex_handoff.py site/demo/out/live/<recording-directory>
site/demo/src/codex-handoff.json` on the preserved recording. The recorder reads
the actual `get_session_state` response and checks the Claude origin and commit.

## Record additional memory and revision examples

From the repository root, put this checkout's `src` directory on
`PYTHONPATH` or install it with `python -m pip install -e .`. Then run
`python site/demo/product_capture.py site/demo/src/product-run.json`.
The probe records [CogniKernel output](src/product-run.json) from temporary
projects and uses real pytest results across two Git commits. It leaves the
existing project store and host profiles outside the run.

## Record another swarm

From the repository root with Python and pytest available, prepare a
disposable checkout with
`python site/demo/swarm_capture.py <run> setup`. Give each worker its own
`record` command using the same run name and one of the roles
`brief-a`, `brief-b`, `upgrade`, or `fresh`. Each successful worker submits
its own one-sentence conclusion with `submit <role> "<claim>"`.

With CogniKernel on `PYTHONPATH`, run
`python site/demo/swarm_capture.py <run> replay site/demo/src/swarm-run.json`
to capture and process those reports in a fresh store. The run artifacts and
store live under the ignored `out/swarm` directory.
