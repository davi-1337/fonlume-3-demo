# FonLume 4 · Voice studio

Press **Enter**, speak in Portuguese or English and press **Enter** again. The left panel shows what the recognizer heard. The right panel shows what the editor would send. Highlight the changes, replay the recording or run the other recognizer on exactly the same audio.

![A synthetic English recording changes Tuesday to Thursday. The editor keeps the final choice.](docs/studio.png)

[Português](docs/portugues.md) · [Models and datasets](https://huggingface.co/collections/davia1337/fonlume-4-6b2096cc96a09ce3b5ced3a5) · [Paper](https://github.com/davi-1337/nexo-model/blob/main/research/fonlume4/paper.md) · [Measurements](https://github.com/davi-1337/nexo-model/tree/main/research/fonlume4/results)

## Run on Apple Silicon

Use a Mac with an Apple Silicon chip and [uv](https://docs.astral.sh/uv/getting-started/installation/). The existing repository keeps its original URL. The current branch runs version 4.

```sh
git clone https://github.com/davi-1337/fonlume-3-demo.git
cd fonlume-3-demo
uv run --locked demo.py
```

The browser opens a local page. A clean installation needs **4.80 GB for model files**, plus Python 3.12 and the locked dependencies. The launcher verifies 25 files against [immutable revisions and SHA-256 hashes](weights.json), downloading missing files from public Hugging Face repositories. No login is required. The default cache is `~/.cache/fonlume-4`. A verified sibling checkout of `nexo-model` can supply the files as well.

- Allow microphone access in the browser, choose the spoken language or Auto and record up to 35 seconds. **Esc** cancels. **Ctrl+C** in the terminal stops the server.
- Choose **Try example** for a synthetic voice generated locally by macOS. The language menu selects speech. The **EN** or **PT** button changes the interface.
- Click **Cohere** or **FonLume 4** to compare recognition. Both use the same samples and the same editor. A second pass over the same take avoids recording it twice.
- Use the changes button to inspect removed words. If the editor suspects a missing passage it returns the original transcript for review. Check numbers, names, decisions and conditions before copying.

## No microphone required

```sh
uv run --locked demo.py --text "Vamos entregar na terça, quer dizer, na quinta, com três, na verdade quatro pessoas."
uv run --locked demo.py --check sample.wav --language en --voice both
uv run --locked --offline demo.py --offline
```

The first two commands print JSON. Supply your own short audio file for the second one. Use the third after installing dependencies and verifying all models. You can also select the unadapted speech model at startup with `--voice base` or print the URL with `--no-browser`. The command line mode prints recognized text to your terminal. The web studio keeps the current recording and text in memory on this Mac and serves only on `127.0.0.1`. Use **Clear session** to discard the take.

## What the experiment shows

[ASR 2B](https://huggingface.co/davia1337/FonLume-4-ASR-2B) adds 16.78 million learned offsets to a six-bit Cohere Transcribe 2 backbone. Live previews can change. On release the studio runs recognition on the entire take and passes the final transcript to [Edit 3B](https://huggingface.co/davia1337/FonLume-4-Edit-3B). Its four-bit Nanbeige4.3-3B backbone uses the same 75.50 million key and value offsets on both passes. A 9,219-parameter decision head can keep the input, edit it or suppress it. An additional lexical verifier checks completed rewrites.

On 374 public English examples, the earlier C4 release corrected 47 of 190 flawed texts exactly and preserved 138 of 184 clean ones. The new routed model reached 66 and 163. After studying errors we added the check used here. The replay reached **64 and 164**, with 290 missing word occurrences instead of 2,229. This exploratory comparison used BF16 for the new editor. The studio uses MLX and can produce different strings. The new speech update showed no reliable improvement over its base across the tested sets. The switch makes both available. See the [breakdown and limitations](https://github.com/davi-1337/nexo-model/tree/main/lab/fonlume4/diagnostics).

## Inspect the weights

The ribbon reacts to sound. The two weight panels sample 48 entries per matrix, and activity counters track projection calls, including preview and verification passes. The coefficients stay fixed during inference. Click a map and choose a layer, a projection or the editor classifier. Hover or use arrow keys to read the original index and signed coefficient. The inspection grid samples at most 96 × 160 positions. The minimum, maximum and RMS use the complete matrix.

![Editor offset matrix with the final row and column selected](docs/weights.png)

## Tests

```sh
uv run --locked python -m unittest discover -s tests
FONLUME_TEST_CACHE="$HOME/.cache/fonlume-4" FONLUME_TEST_WAV="$PWD/sample.wav" \
  uv run --locked python -m unittest discover -s tests
```

The optional integration test accepts a 16 kHz mono speech recording. It compares incremental decoding with the MLX recognizer and exercises real projections and the editor. For isolated browser checks, install Playwright in a temporary prefix and use a locally installed Chrome.

```sh
deps=$(mktemp -d)
npm install --prefix "$deps" playwright@1.66.0
NODE_PATH="$deps/node_modules" node tests/test_studio.mjs
```

With the verified weights and the macOS Luciana voice installed, run the optional end-to-end test from the same shell. It launches the local server, feeds synthetic Portuguese through the browser's recording graph, waits for a preview and a final draft, compares both recognizers and cancels and restarts twice. It never opens a physical microphone.

```sh
NODE_PATH="$deps/node_modules" node tests/test_offline.mjs
```

[Apache 2.0](LICENSE) · [Credits and model terms](NOTICE) · [Previous demo](https://github.com/davi-1337/fonlume-3-demo/tree/01f35f5)
