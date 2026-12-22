"""
웹 UI 실행:  python app.py   →  브라우저에서 http://127.0.0.1:7860
"""
from __future__ import annotations

import atexit
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import gradio as gr
from PIL import Image

from core import (
    DEFAULT_MODEL,
    MODEL_CHOICES,
    MODES,
    SERVICE_TIERS,
    THINKING_LEVELS,
    Region,
    build_context,
    merge_glossary,
    natural_key,
    render,
    save_regions,
    translate_image,
    unique_stem,
)

HEADERS = ["페이지", "번호", "종류", "원문", "번역 (수정 가능)"]
_VALID_KINDS = {"bubble", "narration", "sfx", "sign"}
_temp_dirs: list[Path] = []


def _cleanup_temp_dirs() -> None:
    while _temp_dirs:
        shutil.rmtree(_temp_dirs.pop(0), ignore_errors=True)


atexit.register(_cleanup_temp_dirs)


def _pack(pages: list[dict], outputs: list[Image.Image]) -> str:
    out_dir = Path(tempfile.mkdtemp(prefix="manga_ko_"))
    _temp_dirs.append(out_dir)
    while len(_temp_dirs) > 3:
        shutil.rmtree(_temp_dirs.pop(0), ignore_errors=True)
    zpath = out_dir / "번역결과.zip"
    used_stems: set[str] = set()
    with zipfile.ZipFile(zpath, "w") as z:
        for p, img in zip(pages, outputs):
            stem = unique_stem(p["name"], used_stems)
            png = out_dir / f"{stem}.png"
            img.save(png)
            js = out_dir / f"{stem}.json"
            save_regions(js, p["name"], img.size, [Region.from_dict(d) for d in p["regions"]])
            z.write(png, png.name)
            z.write(js, js.name)
    return str(zpath)


def _table(pages: list[dict]) -> list[list]:
    rows = []
    for pi, p in enumerate(pages, 1):
        for ri, d in enumerate(p["regions"], 1):
            rows.append([pi, ri, d["kind"], d["original"], d["translation"]])
    return rows


def run(
    files,
    api_key,
    model,
    glossary,
    sfx,
    mode="auto",
    detector="gemini",
    lama=False,
    direction="rtl",
    thinking_level="auto",
    service_tier="standard",
    progress=gr.Progress(),
):
    if not files:
        raise gr.Error("이미지를 올려 주세요.")
    api_key = (api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        raise gr.Error("Gemini API 키를 입력하거나 GEMINI_API_KEY 환경변수를 설정하세요.")

    paths = sorted((f if isinstance(f, str) else f.name for f in files), key=lambda p: natural_key(Path(p).name))
    if detector == "local" or lama:
        import models

        for k in (list(models.LOCAL_DETECTOR_KEYS) if detector == "local" else []) + (["lama"] if lama else []):
            progress(0, desc=f"{models.MODELS[k]['label']} 다운로드 중…")
            models.ensure(k)
    pages, outputs = [], []
    auto_names: dict[str, str] = {}
    prev_regions: list[Region] = []
    for i, path in enumerate(paths):
        progress(i / len(paths), desc=f"{i + 1}/{len(paths)} 번역 중: {Path(path).name}")
        with Image.open(path) as im:
            img = im.convert("RGB")
        masks: list = []
        names: list = []
        ctx = build_context(prev_regions)
        gl = merge_glossary(glossary, auto_names)
        try:
            out, regions = translate_image(
                img,
                api_key,
                model,
                gl,
                sfx,
                log=lambda *_: None,
                mode=mode,
                context=ctx,
                names_out=names,
                detector=detector,
                use_lama=lama,
                mask_out=masks,
                rtl=(direction == "rtl"),
                thinking_level=thinking_level,
                service_tier=service_tier,
            )
        except Exception as e:
            raise gr.Error(f"{Path(path).name} 처리 실패: {e}")
        prev_regions = regions
        for k, v in names:
            auto_names.setdefault(k, v)
        pages.append(
            {
                "path": path,
                "name": Path(path).name,
                "regions": [r.to_dict() for r in regions],
                "mask": masks[0] if masks else None,
            }
        )
        outputs.append(out)

    return outputs, _table(pages), _pack(pages, outputs), pages


def rerender(table, pages, lama=False):
    if not pages:
        raise gr.Error("먼저 번역을 실행하세요.")
    rows = table.values.tolist() if hasattr(table, "values") else table
    for row in rows:
        if not row or len(row) < 5:
            continue
        try:
            pi, ri = int(row[0]) - 1, int(row[1]) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= pi < len(pages) and 0 <= ri < len(pages[pi]["regions"]):
            reg = pages[pi]["regions"][ri]
            kind = str(row[2]).strip().lower()
            if kind in _VALID_KINDS:
                reg["kind"] = kind
            reg["translation"] = str(row[4])
    outputs = []
    for p in pages:
        with Image.open(p["path"]) as im:
            img = im.convert("RGB")
        outputs.append(
            render(
                img,
                [Region.from_dict(d) for d in p["regions"]],
                text_mask=p.get("mask"),
                use_lama=bool(lama),
            )
        )
    return outputs, _pack(pages, outputs), pages


with gr.Blocks(title="만화 자동 번역기") as demo:
    gr.Markdown("## 만화 자동 번역 · 식질\n이미지를 올리면 Gemini가 대사를 찾아 한국어로 번역하고, 원문 자리에 넣어 줍니다.")
    pages_state = gr.State([])

    with gr.Row():
        with gr.Column(scale=1):
            files = gr.File(label="만화 이미지 (여러 장 가능)", file_count="multiple", file_types=["image"])
            api_key = gr.Textbox(
                label="Gemini API 키",
                type="password",
                placeholder="비워두면 GEMINI_API_KEY 환경변수 사용",
            )
            model = gr.Dropdown(MODEL_CHOICES, value=DEFAULT_MODEL, label="모델", allow_custom_value=True)
            thinking_level = gr.Dropdown(
                [(v, k) for k, v in THINKING_LEVELS.items()],
                value="low",
                label="사고 강도 (비용·속도)",
            )
            service_tier = gr.Dropdown(
                [(v, k) for k, v in SERVICE_TIERS.items()],
                value="standard",
                label="요금 티어",
            )
            glossary = gr.Textbox(
                label="용어집 / 작품 정보 (선택)",
                lines=4,
                placeholder="예)\nルフィ = 루피\n주인공은 반말, 선생님은 존댓말\n학원 코미디물",
            )
            mode = gr.Dropdown([(v, k) for k, v in MODES.items()], value="auto", label="전송 방식")
            direction = gr.Dropdown(
                [("오른쪽 → 왼쪽 (일본 만화)", "rtl"), ("왼쪽 → 오른쪽 (웹툰·영미·중국)", "ltr")],
                value="rtl",
                label="읽기 방향",
            )
            detector = gr.Dropdown([("Gemini가 찾기", "gemini"), ("로컬 감지 모델 (정확, 95MB)", "local")], value="gemini", label="위치 찾기")
            lama = gr.Checkbox(label="LaMa로 그림 위 글자 지우기 (210MB)", value=False)
            sfx = gr.Checkbox(label="효과음(그림 위 글자)도 번역", value=False)
            run_btn = gr.Button("번역 시작", variant="primary")
        with gr.Column(scale=2):
            gallery = gr.Gallery(label="결과", columns=2, height=720, preview=True)
            download = gr.File(label="결과 다운로드 (PNG + JSON)")

    gr.Markdown("### 번역문 수정\n표에서 번역을 고친 뒤 **다시 그리기**를 누르면 API 호출 없이 바로 반영됩니다. 줄바꿈을 직접 넣고 싶으면 `\\n` 대신 실제 줄바꿈을 입력하세요.")
    table = gr.Dataframe(headers=HEADERS, interactive=True, wrap=True, column_widths=["6%", "6%", "10%", "34%", "44%"])
    rerender_btn = gr.Button("수정 반영해서 다시 그리기")

    run_btn.click(
        run,
        [files, api_key, model, glossary, sfx, mode, detector, lama, direction, thinking_level, service_tier],
        [gallery, table, download, pages_state],
    )
    rerender_btn.click(rerender, [table, pages_state, lama], [gallery, download, pages_state])


if __name__ == "__main__":
    demo.launch(inbrowser=True)
