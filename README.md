# Live captions: Japanese speech to English text

Put a phone near people speaking Japanese and read what they say in English. Captions appear while someone is still talking and settle when the sentence ends.

Speech recognition and translation run on your own Mac. No audio or text is sent to an outside service, and none is saved. The internet is only needed to download the models the first time.

This is an early prototype.

## What you need

- A Mac with Apple silicon, and Python 3.12
- About 1.5 GB of disk space for the models, plus the Python packages, and roughly 2 GB of free memory while it runs

## Start

```bash
git clone https://github.com/gyroid-eth/live-captions.git
cd live-captions
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python server.py
```

Wait for the "Open http://localhost:8911" line, open that address on the Mac, and tap the microphone. Press Ctrl+C to stop.

## Use it from a phone

Phones only allow the microphone on https pages. [Tailscale](https://tailscale.com) can provide one that only your own devices can open. With Tailscale on both the Mac and the phone, and HTTPS enabled for your tailnet:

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
- [Hy-MT2 1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) by Tencent, in the [4-bit MLX version](https://huggingface.co/mlx-community/Hy-MT2-1.8B-4bit), Apache-2.0
- [Silero VAD](https://github.com/snakers4/silero-vad), speech detection, MIT
