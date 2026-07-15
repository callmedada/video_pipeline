# YouTube Mosaic Translator

Download an authorized YouTube video, apply configured mosaic regions, translate Chinese audio into English, generate English TTS dubbing and subtitles, then remux everything into an English-dubbed video.

Use this only for videos you own or have permission to download and transform.

## Requirements

- Python 3.11+
- `ffmpeg` and `ffprobe` available on `PATH`
- An OpenAI API key in `OPENAI_API_KEY`
- PaddleOCR/PaddlePaddle for automatic Chinese text cleanup.
- For automatic hard-subtitle removal: the cloned `third_party/video-subtitle-remover` project and its own AI dependencies.

Install dependencies:

```bash
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install -e ".[dev]"
```

Verify PaddleOCR after installation:

```bash
.venv/bin/python -c "import paddle; paddle.utils.run_check(); from paddleocr import PaddleOCR"
```

Run tests from the virtual environment:

```bash
.venv/bin/python -m pytest -q
```

Configure your API key:

```bash
export OPENAI_API_KEY="sk-..."
```

Optional keys for fully automatic video generation:

```bash
export DEEPSEEK_API_KEY="..."
export PEXELS_API_KEY="..."
```

## Remove YouTube Hard Subtitles

This project includes a local clone of [`YaoFANGUK/video-subtitle-remover`](https://github.com/YaoFANGUK/video-subtitle-remover) at `third_party/video-subtitle-remover`. The wrapper downloads a YouTube video with `yt-dlp`, then runs VSR's CLI to automatically detect and remove all hard subtitles/text:

```bash
youtube-remove-subtitles \
  --url "https://www.youtube.com/watch?v=..." \
  --output-dir output
```

The same mode is also available through the main CLI:

```bash
youtube-mosaic-translator \
  --url "https://www.youtube.com/watch?v=..." \
  --remove-subtitles-only \
  --output-dir output
```

VSR has heavy AI dependencies such as PaddleOCR and Torch. Install those in the VSR environment according to `third_party/video-subtitle-remover/README.md`. If VSR uses a separate virtual environment, point this project at that Python:

```bash
youtube-remove-subtitles \
  --url "https://www.youtube.com/watch?v=..." \
  --vsr-python third_party/video-subtitle-remover/videoEnv/bin/python \
  --output-dir output
```

The default VSR mode is `sttn-auto`, which performs automatic full-video subtitle/text detection when no subtitle area is provided. Other supported modes are `sttn-det`, `lama`, `propainter`, and `opencv`.

## Mosaic Config

Create a YAML file with one or more regions:

```yaml
regions:
  - start: "00:00:02.000"
    end: "00:00:08.500"
    x: 120
    y: 80
    width: 320
    height: 180
    block_size: 18
```

`start` and `end` can be seconds, `MM:SS`, or `HH:MM:SS.mmm`. `width/height` can also be written as `w/h`.

## Run

```bash
youtube-mosaic-translator \
  --url "https://www.youtube.com/watch?v=..." \
  --mosaic-config examples/mosaic.yaml \
  --source-language zh \
  --target-language en \
  --tts-voice alloy \
  --output-dir output
```

## Fully Automatic Video Maker

Generate a new video from a question or topic:

```bash
video-auto-maker generate \
  --question "Why do batteries degrade over time?" \
  --duration 60 \
  --target-language en \
  --output-dir output/battery_video
```

Translate an existing Chinese video into a cleaned English-dubbed video:

```bash
video-auto-maker translate-existing \
  --input input.mp4 \
  --target-language en \
  --output-dir output/translated_video
```

`translate-existing` requires PaddleOCR. If PaddleOCR or PaddlePaddle is missing, the command stops with an installation hint instead of producing an uncleaned video.

Batch mode accepts JSONL. Each line can be either a string question, a `{"question": "..."}` job, or an `{"input": "video.mp4"}` existing-video job:

```bash
video-auto-maker batch --manifest questions.jsonl --output-dir output/batch
```

Model routing defaults:

- DeepSeek: script writing, scene planning, replacement planning.
- OpenAI: transcription, transcript correction, translation, TTS.
- Local tools: OCR cleanup, mosaic, VSR, FFmpeg rendering.

By default, subtitles are added as a selectable subtitle track. To burn subtitles into the video:

```bash
youtube-mosaic-translator \
  --url "https://www.youtube.com/watch?v=..." \
  --mosaic-config examples/mosaic.yaml \
  --subtitle-mode burn \
  --output-dir output
```

## Outputs

- `output/final_en_dub.mp4`: final mosaic video with English dubbing and subtitles
- `output/mosaic_video.mp4`: video-only mosaic result
- `output/english_dub.wav`: generated English TTS audio
- `output/subtitles_en.srt`: generated English subtitles
- `output/transcript_source.json`: original source transcription segments
- `output/translation_segments.json`: translated segment data
- `output/translation.txt`: plain English translation text
- `output/work/`: intermediate downloaded media and TTS segment files

## Notes

The pipeline places each translated TTS segment on the original timeline. Overlong segments are tempo-adjusted and capped to their available time window to reduce overlap with the next sentence, but very dense speech can still sound compressed if the translation is too long.
