"""
명령줄 사용법

  # 한 장 또는 폴더 전체 번역 (결과는 output 폴더에 저장)
  python cli.py translate 입력.png
  python cli.py translate 원본폴더 -o 결과폴더 --glossary 용어집.txt --sfx

  # 결과 폴더의 .json 에서 번역문만 고친 뒤 API 호출 없이 다시 그리기
  python cli.py render 원본.png 결과폴더/원본.json -o 수정본.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

from PIL import Image

from core import (
    DEFAULT_MODEL,
    build_context,
    format_usage,
    merge_glossary,
    merge_usage,
    draw_debug,
    load_regions,
    natural_key,
    render,
    save_regions,
    translate_image,
    unique_stem,
)

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def cmd_translate(args):
    src = Path(args.input)
    if not src.exists():
        sys.exit(f"입력 경로를 찾을 수 없습니다: {src}")
    files = sorted((p for p in src.iterdir() if p.suffix.lower() in IMG_EXT), key=natural_key) if src.is_dir() else [src]
    if not files:
        sys.exit("번역할 이미지가 없습니다.")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    glossary = ""
    if args.glossary:
        try:
            g = Path(args.glossary)
            is_file = g.is_file()
        except OSError:
            is_file = False
        glossary = g.read_text(encoding="utf-8") if is_file else args.glossary

    need = (["bubble_detector", "detector"] if args.detector == "local" else []) + (["lama"] if args.lama else [])
    if args.device != "auto" or need:
        import models

        models.set_device(args.device)
    if need:
        for k in need:
            if not models.is_available(k):
                print(f"{models.MODELS[k]['label']} 다운로드 중 ({models.MODELS[k]['size_mb']}MB)…")
                models.ensure(k, lambda g, t: print(f"\r  {g >> 20} / {t >> 20} MB", end="", flush=True))
                print()

    import threading
    from concurrent.futures import ThreadPoolExecutor

    font_map = {
        k: v
        for k, v in (("narration", args.font_narration), ("sfx", args.font_sfx))
        if v
    } or None
    auto_names: dict[str, str] = {}
    total_usage: dict = {}
    done: dict[int, list] = {}
    failed = 0
    lock = threading.Lock()
    stop_event = threading.Event()
    workers = max(1, args.workers)
    used_stems: set[str] = set()
    stems = [unique_stem(f.name, used_stems) for f in files]

    def context_for(i: int) -> str:
        with lock:  # 바로 앞 페이지가 아직이면, 끝난 가장 가까운 앞 페이지
            for p in range(i - 1, max(-1, i - 2 - workers), -1):
                if done.get(p):
                    return build_context(done[p])
        return ""

    def one(i: int, f: Path):
        nonlocal failed
        if stop_event.is_set():
            return
        stem = stems[i]
        out_png = out_dir / f"{stem}.png"
        out_json = out_dir / f"{stem}.json"
        if args.skip_existing and out_png.is_file() and out_json.is_file():
            try:
                existing_regs = load_regions(out_json)
            except Exception:
                existing_regs = []
            with lock:
                done[i] = existing_regs
            print(f"[{i + 1}/{len(files)}] {f.name} 건너뜀 (이미 존재)")
            return
        print(f"[{i + 1}/{len(files)}] {f.name} 시작")
        names: list = []
        usage: dict = {}
        try:
            with Image.open(f) as im:
                img = im.convert("RGB")
            with lock:
                gl = merge_glossary(glossary, auto_names)
            result, regions = translate_image(
                img,
                args.api_key,
                args.model,
                gl,
                args.sfx,
                args.font,
                log=lambda m: print(f"  {f.name}: {m.strip()}"),
                mode=args.mode,
                context=context_for(i),
                names_out=names,
                detector=args.detector,
                use_lama=args.lama,
                stop_event=stop_event,
                rtl=(args.direction == "rtl"),
                font_map=font_map,
                thinking_level=args.thinking_level,
                service_tier=args.service_tier,
                usage_out=usage,
            )
        except InterruptedError:
            return
        except Exception as e:
            with lock:
                failed += 1
            print(f"  {f.name} 실패: {e}")
            if "API 키 오류" in str(e):
                if not stop_event.is_set():
                    stop_event.set()
                    print("API 키 오류로 남은 페이지 번역을 중단합니다.")
            return
        with lock:
            done[i] = regions
            for k, v in names:
                auto_names.setdefault(k, v)
            if usage:
                merge_usage(total_usage, usage)
        result.save(out_png)
        save_regions(out_json, f.name, img.size, regions)
        if args.debug:
            draw_debug(img, regions).save(out_dir / f"{stem}_boxes.png")
        print(f"  {f.name} 완료 ({len(regions)}개)")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in [ex.submit(one, i, f) for i, f in enumerate(files)]:
            fut.result()

    if auto_names:
        (out_dir / "자동용어집.txt").write_text(
            "\n".join(f"{k} = {v}" for k, v in auto_names.items()), encoding="utf-8"
        )
    if total_usage.get("calls"):
        print(f"총 사용량: {format_usage(total_usage)}")
    if failed > 0:
        print(f"완료 (성공 {len(files) - failed}장, 실패 {failed}장) → {out_dir.resolve()}")
        sys.exit(1)
    print(f"완료 → {out_dir.resolve()}")


def cmd_render(args):
    if args.device != "auto" or args.lama:
        import models

        models.set_device(args.device)
    font_map = {
        k: v
        for k, v in (("narration", args.font_narration), ("sfx", args.font_sfx))
        if v
    } or None
    with Image.open(args.image) as im:
        img = im.convert("RGB")
    regions = load_regions(args.json)
    out = args.output or str(Path(args.image).with_name(Path(args.image).stem + "_ko.png"))
    render(img, regions, args.font, use_lama=args.lama, font_map=font_map).save(out)
    print(f"저장 → {out}")


def main():
    ap = argparse.ArgumentParser(description="Gemini 만화 자동 번역/식질")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("translate", help="이미지/폴더 번역")
    t.add_argument("input", help="이미지 파일 또는 폴더")
    t.add_argument("-o", "--output", default="output", help="결과 폴더 (기본: output)")
    t.add_argument("--api-key", help="Gemini API 키 (생략 시 GEMINI_API_KEY 환경변수)")
    t.add_argument("--model", default=DEFAULT_MODEL, help=f"모델 이름 (기본: {DEFAULT_MODEL})")
    t.add_argument(
        "--thinking-level",
        choices=["auto", "minimal", "low", "medium", "high"],
        default="auto",
        help="Gemini 사고(Thinking) 강도 (기본: auto, 비용·속도 절약은 low/minimal)",
    )
    t.add_argument(
        "--service-tier",
        choices=["standard", "flex"],
        default="standard",
        help="API 서비스 티어: standard(빠름, 기본) / flex(50%% 할인, 지연 가능)",
    )
    t.add_argument("--glossary", help="용어집 파일 경로 또는 문자열 (예: 'ナルト=나루토, 반말 사용')")
    t.add_argument("--sfx", action="store_true", help="그림 위 효과음도 번역")
    t.add_argument(
        "--mode",
        choices=["auto", "page", "text"],
        default="auto",
        help="auto=페이지 전송 후 차단되면 텍스트만 / page=페이지만 / text=말풍선만 잘라서 전송",
    )
    t.add_argument(
        "--direction",
        choices=["rtl", "ltr"],
        default="rtl",
        help="읽기 방향: rtl=오른쪽→왼쪽(일본 만화, 기본) / ltr=왼쪽→오른쪽(웹툰·영미·중국)",
    )
    t.add_argument("--font", help="대사/기본 한글 폰트 경로 (.ttf/.otf)")
    t.add_argument("--font-narration", help="나레이션 전용 폰트 경로 (생략 시 기본 폰트)")
    t.add_argument("--font-sfx", help="효과음 전용 폰트 경로 (생략 시 기본 폰트)")
    t.add_argument("--detector", choices=["gemini", "local"], default="gemini", help="글자 위치 찾기: gemini / local(로컬 감지 모델, 더 정확)")
    t.add_argument("--lama", action="store_true", help="그림 위 글자를 LaMa로 지우기")
    t.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto", help="로컬 AI 가속 장치: auto(GPU 우선) / gpu / cpu")
    t.add_argument("--workers", type=int, default=2, help="동시에 번역할 페이지 수 (기본 2)")
    t.add_argument("--skip-existing", action="store_true", help="이미 결과(.png/.json)가 있으면 건너뜀")
    t.add_argument("--debug", action="store_true", help="감지 박스 확인용 이미지도 저장")
    t.set_defaults(func=cmd_translate)

    r = sub.add_parser("render", help="수정한 json으로 다시 그리기 (API 호출 없음)")
    r.add_argument("image", help="원본 이미지")
    r.add_argument("json", help="translate 가 만든 .json")
    r.add_argument("-o", "--output", help="저장 경로")
    r.add_argument("--font", help="대사/기본 한글 폰트 경로")
    r.add_argument("--font-narration", help="나레이션 전용 폰트 경로")
    r.add_argument("--font-sfx", help="효과음 전용 폰트 경로")
    r.add_argument("--lama", action="store_true", help="그림 위 글자를 LaMa로 지우기")
    r.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto", help="로컬 AI 가속 장치: auto / gpu / cpu")
    r.set_defaults(func=cmd_render)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
