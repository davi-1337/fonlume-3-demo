# Fonlume 3

Press **Enter**, speak in Portuguese or English, then press **Enter** again. Read the transcript beside the proposed edit and click either weight map to inspect the adapter as it runs.

![Fonlume transcribing a synthetic English sample and keeping Thursday morning after a spoken correction](docs/studio.png)

[Portuguese preview](docs/estudio.png) · [Model collection](https://huggingface.co/collections/davia1337/fonlume-3-6b1f40ce71bfb89b06122bc1) · [Training and benchmarks](https://github.com/davi-1337/nexo-model)

## Run on a Mac

Use **Apple Silicon** and [uv](https://docs.astral.sh/uv/getting-started/installation/). Install uv with `brew install uv` if needed.

```sh
git clone https://github.com/davi-1337/fonlume-3-demo.git
cd fonlume-3-demo
uv run --locked demo.py
```

The launcher opens a local page. It checks 23 files, downloads any missing weights from Hugging Face without a login and verifies SHA-256 digests. A clean install needs **4.61 GB for models**, plus Python 3.12 and the locked packages. Files stay in `~/.cache/fonlume-3`. Verified weights in a sibling `nexo-model` checkout also work. `python3 demo.py` uses the same environment when uv is available.

- **Enter** starts and stops a take of up to 35 seconds. Allow the browser to use the microphone. **Esc** cancels. **Ctrl+C** in the terminal stops the server.
- **Testar exemplo** uses the Mac's built-in synthetic voice. Choose **English** for the English example. The **EN** button changes the interface independently.
- **Importar áudio** accepts a local clip. Play it back, compare both texts and copy the one you prefer. Clear the session to discard the take.
- To run offline after setup, use `uv run --offline --locked demo.py --offline`.

## What lights up

[Field S8](https://huggingface.co/davia1337/Fonlume-3-Field-2B) runs over a six-bit Cohere Transcribe 2 model. While you speak it periodically rechecks the accumulated audio. When you stop it processes the full recording. Only that transcript goes to [Context C4](https://huggingface.co/davia1337/Fonlume-3-Context-3B), a writing adapter on a four-bit Nanbeige4.3-3B base.

The ribbon reacts to microphone volume. Each grid samples **48 coefficients per matrix**. Pulses count calls to the adapted query and value projections, including previews. The weights stay fixed. Open a grid and select a layer, projection and matrix to inspect all its signed FP32 values with the pointer or arrow keys.

In the Portuguese example S8 heard “Se tiver vaga, reserva para terça, perdão, quinta de manhã.” C4 returned “Se tiver vaga, reserva para quinta de manhã.” On the public English editing test C4 still changed 46 of 184 messages that needed no edits. Check names, dates, amounts and conditions.

## Privacy and tests

The browser sends audio to Python on `127.0.0.1`. Inference uses MLX on this Mac. The web demo keeps microphone audio and text in memory, with no history or analytics. The optional `--check` command prints the result to your terminal.

```sh
uv run --locked python -m unittest discover -s tests
uv run --locked demo.py --offline --check sample.wav --language pt
```

Use your own short recording for the second command. To include real model parity in the suite, set `FONLUME_TEST_CACHE` to the verified cache and `FONLUME_TEST_WAV` to a short 16 kHz mono speech file.

[Apache 2.0](LICENSE) · [Credits and model terms](NOTICE) · [Pinned releases](weights.json)
