# Third-party notices

moonlight-ml uses the following third-party software and data. Each keeps its own license; this file only summarizes them. The license texts are in the linked projects and in each installed package.

## Layout detection

| Component | Used for | License |
|---|---|---|
| [DocLayout-YOLO](https://github.com/opendatalab/DocLayout-YOLO) (`doclayout_yolo` on PyPI) | Model architecture and inference code (`from doclayout_yolo import YOLOv10`) | AGPL-3.0 |
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | DocLayout-YOLO is derived from Ultralytics code | AGPL-3.0 |
| [DocLayout-YOLO-DocStructBench weights](https://huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench) (`doclayout_yolo_docstructbench_imgsz1024.pt`) | Pretrained model weights, downloaded separately and not included in this repository | Apache-2.0 |

DocLayout-YOLO is licensed under the GNU Affero General Public License v3.0, and so is this service. See [LICENSE](./LICENSE).

## Python packages

Runtime dependencies that `main.py` uses directly (imported, or required by FastAPI file uploads and the asyncpg database URL). Versions are not pinned in `requirements.txt`; the license is the one declared on PyPI as of 2026-12.

| Package | License |
|---|---|
| [PyTorch](https://pytorch.org) (`torch`) | BSD-3-Clause AND bundled components (Apache-2.0, Apache-2.0 WITH LLVM-exception, BSD-2-Clause, BSL-1.0, ISC, MIT, Zlib) |
| [FastAPI](https://github.com/fastapi/fastapi) | MIT |
| [Starlette](https://github.com/Kludex/starlette) | BSD-3-Clause |
| [Uvicorn](https://github.com/Kludex/uvicorn) | BSD-3-Clause |
| [python-multipart](https://github.com/Kludex/python-multipart) | Apache-2.0 |
| [SQLAlchemy](https://www.sqlalchemy.org) | MIT |
| [asyncpg](https://github.com/MagicStack/asyncpg) | Apache-2.0 |
| [Sentry SDK](https://github.com/getsentry/sentry-python) (`sentry-sdk`) | MIT |
| [logtail-python](https://github.com/logtail/logtail-python) | ISC |
| [prometheus_client](https://github.com/prometheus/client_python) | Apache-2.0 AND BSD-2-Clause |
| [psutil](https://github.com/giampaolo/psutil) | BSD-3-Clause |
| [Requests](https://github.com/psf/requests) | Apache-2.0 |
| [colorlog](https://github.com/borntyping/python-colorlog) | MIT |
| [python-dotenv](https://github.com/theskumar/python-dotenv) | BSD-3-Clause |

The other packages in `requirements.txt` are not imported by `main.py`.
