# Live captions: Japanese speech to English text

Put a phone near people speaking Japanese and read what they say in English. Captions appear while someone is still talking and settle when the sentence ends.

Speech recognition and translation run on your own computer. No audio or text is sent to an outside service, and none is saved. The internet is only needed to download the models the first time.

This is an early prototype.

## What you need

- A Mac with Apple silicon, or a Windows PC with a graphics card ([see below](#windows))
- Python 3.12
- About 1.5 GB of disk space for the models, plus the Python packages, and roughly 2 GB of free memory while it runs

## Start on a Mac

```bash
git clone https://github.com/gyroid-eth/live-captions.git
cd live-captions
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python server.py
```

Wait for the "Open http://localhost:8911" line, open that address on the same computer, and tap the microphone. Press Ctrl+C to stop.

## Windows

On Windows the translation runs on [llama.cpp](https://github.com/ggml-org/llama.cpp), which works with NVIDIA, AMD and Intel graphics cards through Vulkan. Speech recognition runs on the CPU. You do not need CUDA or WSL.

In PowerShell, with [Python 3.12](https://www.python.org/downloads/) and [Git](https://git-scm.com/download/win) installed:

```powershell
winget install --id ggml.llamacpp -e
```

Open a new PowerShell window so that it finds `llama-server`, then:

```powershell
git clone https://github.com/gyroid-eth/live-captions.git
cd live-captions
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python server.py
```

Open http://localhost:8911 in Chrome or Edge and tap the microphone. The app starts and stops `llama-server` by itself.

### Windows GPU tips

- **Check that your card is found.** `llama-server --list-devices` should list it. If the list is empty, update the graphics driver.
- **More than one card?** Pick one before you start the app, using the name from that list. The order can differ from the one in `nvidia-smi`.

  ```powershell
  $env:LLAMA_ARG_DEVICE = "Vulkan1"
  .venv\Scripts\python server.py
  ```

- **Memory.** The translation used about 1.3 GB of graphics memory on an RTX 3060. It is freed about a minute after the last page disconnects.
- **The first start is slow.** The app downloads about 1.4 GB of models, and the graphics driver prepares itself. Later starts take a few seconds.
- **Using another llama.cpp build,** such as the CUDA one? Point the app at it: `$env:LLAMA_SERVER = "C:\path\to\llama-server.exe"`.
- **"llama-server stopped"?** Run `llama-server --list-devices` in the same window to see the error. If port 8912 is taken, choose another with `$env:LLAMA_PORT = "8922"`.
- **No captions from the microphone?** In Windows Settings, under Privacy & security > Microphone, allow desktop apps to use it.
- **Laptops:** plug in the power. On battery, Windows may slow the graphics card down.

Tested on Windows 11 with an RTX 3060 and llama.cpp b13642, using synthetic speech. AMD and Intel cards have not been tested.

## Use it from a phone

Phones only allow the microphone on https pages. [Tailscale](https://tailscale.com) can provide one that only your own devices can open. With Tailscale on both the computer and the phone, and HTTPS enabled for your tailnet:

```bash
tailscale serve --bg --https=11443 http://127.0.0.1:8911
```

Open the address it prints on the phone. To close it again:

```bash
tailscale serve --https=11443 off
```

There is no password. Anyone who can open the address can use it, so keep it inside your tailnet and do not use `tailscale funnel`. Two phones can connect at once.

## Speed

Measured on an Apple M5 Mac with 12 synthetic Japanese sentences played at normal speed over faint noise. This does not include the network delay to a phone.

| | Median | Slowest |
|---|---|---|
| Start of speech to first English | 0.66 s | 0.96 s |
| End of speech to final English | 0.75 s | 0.99 s |

On Windows with an RTX 3060, a synthetic six-line conversation took a median of 0.77 s and at most 1.13 s from the end of speech to the final English.

The rule that finds the end of a sentence was adjusted slightly after this measurement.

## Known limits

- Misheard Japanese becomes wrong English. Do not rely on it for medical, legal or safety matters.
- Questions sometimes come out as statements.
- Loud chatter in the background can join two sentences. Several people talking at once has not been tested.
- It listens for Japanese only.

Please tell people before you caption their conversation.

## Models

These are downloaded from their publishers and are not part of this repository.

- [Kanaria](https://huggingface.co/Parakeet-Inc/kanaria), Japanese speech recognition, Apache-2.0
- [Hy-MT2 1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) by Tencent, Apache-2.0. Macs use the [4-bit MLX version](https://huggingface.co/mlx-community/Hy-MT2-1.8B-4bit), other computers the [4-bit GGUF version](https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF)
- [Silero VAD](https://github.com/snakers4/silero-vad), speech detection, MIT
