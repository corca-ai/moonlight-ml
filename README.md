# moonlight-ml

Document layout detection service for [Moonlight](https://www.themoonlight.io), an AI paper reader by Corca, Inc.

The service takes an image of a PDF page and returns the regions it detects (titles, text, figures, tables, formulas and their captions) as class labels with normalized bounding boxes. It is built on [DocLayout-YOLO](https://github.com/opendatalab/DocLayout-YOLO).

## Getting started

Requires Python 3.9+. An NVIDIA GPU with CUDA is recommended; the service also runs on CPU, slowly.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download `doclayout_yolo_docstructbench_imgsz1024.pt` from [juliozhao/DocLayout-YOLO-DocStructBench](https://huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench) and place it next to `main.py`.

Set the configuration in the environment or in a `.env` file:

| Variable | |
|---|---|
| `DATABASE_URL` | Required. PostgreSQL URL for the result cache. If the database is unreachable, the service runs without the cache. |
| `SENTRY_DSN` | Optional. Error reporting. |
| `LOG_LEVEL` | Optional. Defaults to `INFO`. |

Start the server:

```bash
uvicorn main:app --port 8000
```

## API

`POST /detect?url=<PDF URL>&page_index=<0-based page>` with the page image as the multipart field `file`:

```json
[{ "box_cls": 3, "box_xywhn": [0.5, 0.4, 0.6, 0.3] }]
```

`box_xywhn` is `[center_x, center_y, width, height]`, each normalized to 0–1. `box_cls` is one of 0 title, 1 plain text, 2 abandon, 3 figure, 4 figure caption, 5 table, 6 table caption, 7 table footnote, 8 isolated formula, 9 formula caption.

## License

Copyright (C) 2024-2026 Corca, Inc.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License as published by the Free Software Foundation, version 3.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](./LICENSE) for details.

Third-party components and the model weights keep their own licenses. See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
