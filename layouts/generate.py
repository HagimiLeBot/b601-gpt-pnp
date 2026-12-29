#!/usr/bin/env python3
"""Build the paired V3 field sheets and blank logs. No hardware or network use."""
import argparse
import csv
import json
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFError, TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
W, H = landscape(A4)
LEFT, RIGHT = 22, W - 22
SPAN = RIGHT - LEFT
NAVY, TEAL, INK = "#173650", "#056E67", "#18344D"
MUTED, RULE, WHITE, TINT = "#425F76", "#B8CBD7", "#FFFFFF", "#F1F6F9"
DYES = {"blue": "#164F95", "orange": "#994108"}
LAYOUTS = {
    "D1": ("blue", "orange", "blue", 37),
    "D2": ("blue", "orange", "orange", 41),
    "D3": ("orange", "blue", "blue", 38),
    "D4": ("orange", "blue", "orange", 42),
}
FIELDS = [
    "policy", "selector_id", "prompt_revision", "session", "date", "rule_decision",
    "gpt_decision", "run_status", "first_attempt", "target_lifted", "operator_placed",
    "after_home", "moved_before_photo", "intervention", "evidence_id", "notes",
]


def schedule():
    """Reject layout, ordering and language errors before printing an answer key."""
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    if protocol["geometry"] != dict(row="lower", center_spacing_mm=95, orange_edge_mm=30, angle_deg=0):
        raise ValueError("Unexpected geometry. Review the print instructions.")
    rows = protocol["trials"]
    if [r["condition"] for r in rows] != "D3 D4 D2 D1 D1 D2 D4 D3".split():
        raise ValueError("Expected the V5 eight-trial order")
    categories = "direct negation side correction side correction direct negation".split()
    for i, r in enumerate(rows):
        if (r["trial"], r["pair"], r["category"]) != (f"C{i + 1:02d}", "ABCD"[i // 2], categories[i]):
            raise ValueError(f"Unexpected ID, pair or command type at row {i + 1}")
        if (r["left"], r["right"], r["target"], r["reference_id"]) != LAYOUTS[r["condition"]]:
            raise ValueError(f"Inconsistent geometry or target for {r['trial']}")
        if not any("\u4e00" <= c <= "\u9fff" for c in r["command_zh"]) or not r["translation_en"].strip():
            raise ValueError(f"Missing prompt or translation for {r['trial']}")
    return rows


def logs(folder, rows, lang):
    cols = ["trial", "pair", "condition", "reference_id", "left", "right", "target",
            "target_side", "category", "command_zh", "translation_en", "row", "angle_deg",
            "center_spacing_mm", "orange_edge_mm"]
    path = folder / "eight_trials.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols + FIELDS)
        if lang == "zh":
            headers = [
                "轮次", "配对", "摆位编号", "参考编号", "左侧", "右侧", "计分目标", "目标侧", "类型",
                "原始中文口令", "英文译义", "所在行", "角度（度）", "中心距（毫米）", "橙块边长（毫米）",
                "策略", "选色模型", "提示配置", "批次编号", "日期", "规则选色", "GPT选色", "执行状态",
                "首次尝试颜色", "目标已夹起", "最终放妥", "回零后照片", "拍照前移块", "现场干预", "记录编号", "备注"
            ]
            if len(headers) != len(writer.fieldnames):
                raise ValueError("Mismatched translated log headers")
            writer.writerow(dict(zip(writer.fieldnames, headers)))
        else:
            writer.writeheader()
        for r in rows:
            item = dict(r, row="lower", angle_deg=0, center_spacing_mm=95, orange_edge_mm=30,
                        target_side="left" if r["target"] == r["left"] else "right")
            if lang == "zh":
                translations = dict(lower="下排", blue="蓝", orange="橙", left="左下", right="右下",
                                    direct="直接指定", negation="排除一块", side="按位置选", correction="中途改口")
                for field in ("row", "target", "target_side", "left", "right", "category"):
                    item[field] = translations[item[field]]
            writer.writerow(item)


def fonts(cjk, index, need_chinese):
    for alias, filename in (("Body", "Vera.ttf"), ("Strong", "VeraBd.ttf")):
        path = Path(reportlab.__file__).parent / "fonts" / filename
        pdfmetrics.registerFont(TTFont(alias, str(path)))
    if not need_chinese:
        return
    candidates = [cjk.expanduser()] if cjk else [
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
        Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
        Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/simhei.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            try:
                font = TTFont("Chinese", str(path), subfontIndex=index)
                if all(font.face.charToGlyph.get(ord(c)) for c in "蓝橙块"):
                    pdfmetrics.registerFont(font)
                    return
            except (ValueError, OSError, IndexError, KeyError, pdfmetrics.FontError, TTFError):
                continue
    raise SystemExit("Choose a Chinese TrueType file with --font or use --translations-only.")


class Sheet:
    def __init__(self, filename, lang, translations_only):
        self.zh = lang == "zh"
        self.translations_only = translations_only
        self.c = Canvas(str(filename), pagesize=(W, H), pageCompression=1, invariant=1)
        self.c.setTitle(self.t("B601-DM two-cube selection and placement", "B601-DM 双块选色与抓放记录表"))
        self.c.setAuthor("B601-DM")
        self.c.setCreator("B601-DM field sheet generator")

    def t(self, en, zh):
        return zh if self.zh else en

    def rect(self, x, y, w, h, fill, edge=None):
        c = self.c
        c.setFillColor(HexColor(fill))
        c.setLineWidth(.5)
        if edge:
            c.setStrokeColor(HexColor(edge))
        c.rect(x, H - y - h, w, h, stroke=int(bool(edge)), fill=1)

    def line(self, x, y, xx, yy, color=RULE, weight=.5):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(weight)
        self.c.line(x, H - y, xx, H - yy)

    def text(self, x, center, text, size=10, color=INK, bold=False, width=None, align="left"):
        """Center baselines optically and check every CJK glyph and text box."""
        runs = []
        for ch in text:
            face = "Chinese" if ord(ch) > 255 else ("Strong" if bold else "Body")
            if not pdfmetrics.getFont(face).face.charToGlyph.get(ord(ch)) and ch != " ":
                raise ValueError(f"Missing character {ch!r} in {face}")
            if not runs or runs[-1][0] != face:
                runs.append([face, ""])
            runs[-1][1] += ch
        full = sum(pdfmetrics.stringWidth(s, f, size) for f, s in runs)
        if width and full > width:
            size *= width / full
            full = width
            if size < 8.1:
                raise ValueError(f"Reflow this label ({size:.2f} pt): {text}")
        x -= full * {"left": 0, "center": .5, "right": 1}[align]
        c = self.c
        c.setFillColor(HexColor(color))
        for face, run in runs:
            obj = c.beginText(x, H - center - size * (.33 if face == "Chinese" else .34))
            obj.setFont(face, size)
            if bold and face == "Chinese":
                c.saveState()
                c.setStrokeColor(HexColor(color))
                c.setLineWidth(.026 * size)
                obj.setTextRenderMode(2)
            obj.textOut(run)
            c.drawText(obj)
            if bold and face == "Chinese":
                c.restoreState()
            x += pdfmetrics.stringWidth(run, face, size)

    def head(self, page, title, subtitle):
        self.rect(0, 0, W, 4, TEAL)
        self.text(LEFT, 27, "GPT", 18.3, TEAL, True)
        self.line(LEFT+52, 16, LEFT+52, 37, RULE, 1)
        self.text(LEFT+63, 27, title, 17.5, NAVY, True, SPAN-314)
        self.text(RIGHT, 18, f"B601-DM    /    {page:02d}  /  02", 9.5, MUTED, True, align="right")
        self.text(RIGHT, 35, self.t("Frozen V3 policies   /   V5 trial order",
                                   "V3 冻结策略    /    V5 摆位顺序"), 10.1, NAVY, True, 242, "right")
        self.text(LEFT, 52, subtitle, 10.1, MUTED, width=SPAN)

    def table(self, top, cols, names, rows, rh, header=24, pairs=False):
        if len(cols) != len(names) or sum(cols) > SPAN + 0.01:
            raise ValueError("Table is wider than the page or has missing columns")
        x = LEFT
        self.rect(x, top, sum(cols), header, NAVY)
        for w, name in zip(cols, names):
            self.text(x+w/2, top+header/2, name, 9.6, WHITE, True, w-5, "center")
            x += w
        for i in range(rows):
            y = top + header + rh * i
            shade = NAVY if pairs and (i//2) % 2 else TEAL
            self.rect(LEFT, y, sum(cols), rh, TINT if i % 2 else WHITE, RULE)
            self.rect(LEFT, y, 2.2, rh, shade)
            x = LEFT
            for w in cols[:-1]:
                x += w
                self.line(x, y, x, y+rh)
            if pairs and i in (2, 4, 6):
                self.line(LEFT, y, LEFT+sum(cols), y, shade, 1)

    def panel(self, x, top, w, title, rows, color):
        self.rect(x, top, w, 21, color)
        self.text(x+8, top+10.5, title, 10.5, WHITE, True, w-16)
        for i, (a, b) in enumerate(rows):
            y = top + 21 + 21 * i
            self.rect(x, y, w, 21, TINT if i % 2 == 0 else WHITE, RULE)
            self.text(x+8, y+10.5, a, 9.5, color, True, 70)
            self.text(x+85, y+10.5, b, 9.6, INK, False, w-92)

    def cube(self, x, y, color, width=48, h=21, short=False):
        self.rect(x-width/2, y-h/2, width, h, DYES[color])
        word = color[0].upper() if short else color.title()
        self.text(x, y, self.t(word, "蓝" if color == "blue" else "橙"),
                  10.2 if not self.zh else 11.3, WHITE, True, width-5, "center")

    def footer(self, notes, attention):
        for row, (label, value) in enumerate(notes):
            y = 525 + 19*row
            self.text(LEFT, y, label, 10, TEAL, True, 70)
            self.text(LEFT+76, y, value, 9.6, INK, width=SPAN-76)
        self.rect(LEFT, 559, SPAN, 20, "#FFF0DE")
        self.text(LEFT+8, 569, attention[0], 9.6, DYES["orange"], True, 63)
        self.text(LEFT+76, 569, attention[1], 9.4, DYES["orange"], width=SPAN-82)

    def field(self, rows):
        t = self.t
        self.head(1, t("Two-cube selection and placement", "双块选色与抓放记录表"),
                  t("Use one copy per policy. In the overhead view, center the cubes 95 mm apart in the lower row at 0°. Leave the upper row empty. See page 2 for commands.",
                    "每个策略单独记录。按俯视画面左右摆放，下排两块中心相距 95 mm，均为 0°，上排留空。按第 2 页原始口令逐轮提交。"))
        cols = [39, 33, 35, 61, 61, 86, 52, 52, 56, 43, 51, 54]
        cols.append(SPAN-sum(cols))
        labels = t(["Trial", "Pair", "Code", "Lower left", "Lower right", "Target", "GPT", "Rule",
                    "First try", "Lift", "Placed", "Photo", "Notes"],
                   ["轮次", "配对", "条件", "左下框", "右下框", "计分目标", "GPT", "规则",
                    "首抓颜色", "夹起", "放妥", "照片", "备注"])
        self.table(67, cols, labels, 8, 37.25, 25, True)
        for i, r in enumerate(rows):
            mid = 92 + (i+.5)*37.25
            x = LEFT
            for j, field in enumerate(("trial", "pair", "condition", "left", "right", "target")):
                val = r[field]
                w = cols[j]
                if field in ("left", "right"):
                    self.cube(x+w/2, mid, val, 48 if not self.zh else 25)
                else:
                    shade = INK if not j else (NAVY if (i//2)%2 else TEAL)
                    if field == "target":
                        shade = DYES[val]
                        side = t("left", "左下") if val == r["left"] else t("right", "右下")
                        val = t(f"{val.title()} / {side}", side + (" 蓝块" if val=="blue" else " 橙块"))
                    self.text(x+w/2, mid, val, 10.4 if j else 11, shade, True, w-6, "center")
                x += w
        tw = (SPAN - 13)/2
        self.panel(LEFT, 400, tw, t("Run details", "批次信息"), [
            (t("Policy", "策略"), t("ACT V3 60K    /    SmolVLA V3 20K    (circle one)", "ACT V3 60K    /    SmolVLA V3 20K    （圈选一项）")),
            (t("Session", "批次"), t("ID ________________     Date ________________", "编号 __________________     日期 _________________")),
            (t("Selector", "选色模型"), t("Model ______________    Prompt ID ______", "型号 __________________     提示配置 _____________")),
            (t("First try", "首次尝试"), t("Mark B, O, ? if unclear or - for no attempt.", "填蓝、橙、不明或未尝试。换目标也保留首次选择。"))], TEAL)
        self.panel(LEFT + tw + 13, 400, tw, t("Results by layout ID", "按摆位编号汇总"), [
            (t("Correct", "选色正确"), t("GPT ____ / 8                Rule ____ / 8", "GPT ____ / 8                 规则 ____ / 8")),
            (t("Run status", "启动情况"), t("Started ____     Blocked ____     Startup faults ____", "已执行 ____      已拦截 ____      启动故障 ____")),
            (t("Placed", "自主放妥"), t("Blue ____ / 4      Orange ____ / 4      Total ____ / 8", "蓝块 ____ / 4      橙块 ____ / 4       合计 ____ / 8")),
            (t("Photo", "回零照片"), t("I inside    O outside    M moved early    ? unclear", "填框内、框外、已移块或不明。未拍填横线。"))], NAVY)
        self.footer([
            (t("Placement", "计分标准"), t("Mark Y, N or ? for Lift and Placed. The arm must lift the target, release it fully inside the dashed center box and leave it still for at least 2 s.",
                                    "夹起、放妥分别填是、否或待定。须夹起目标，在中央大虚线框内自主松爪，整块不压线并稳定至少 2 秒。")),
            (t("Evidence", "留证"), t("Keep the operator verdict and the post-home photo separate. If a cube was reset before capture, mark M and exclude the photo as landing evidence.",
                                    "现场判定和回零后照片分别记录。若拍摄前已手动摆回，注明已移块，该照片不能用于判定实际落点。"))],
            (t("Safety", "现场安全"), t("Clear the work area. Keep the cutoff accessible. Wait for the arm to return home and stop, then wait for photos to finish before resetting.",
                                       "启动前清空工作区，保持断电开关可触及。机械臂回零停稳且拍照结束后再重摆。遇险立即断电。")))
        self.c.showPage()

    def diagram(self, x, top, width, left, right, pairs):
        t = self.t
        self.rect(x, top, width, 139, TINT, RULE)
        self.text(x+10, top+16, t("Pairs ", "配对 ")+pairs, 10.5, TEAL, True, 102)
        self.text(x+10, top+41, t("Top row empty", "上排留空"), 9.7, MUTED, width=99)
        self.text(x+10, top+64, t("Center box", "中央虚线框"), 9.7, NAVY, True, 97)
        self.text(x+10, top+91, t("Left", "左下") + "   " + t(left.title(), "蓝块" if left=="blue" else "橙块"),
                  9.5, DYES[left], True, 98)
        self.text(x+10, top+109, t("Right", "右下") + "   " + t(right.title(), "蓝块" if right=="blue" else "橙块"),
                  9.5, DYES[right], True, 98)
        cx = x+width-66
        self.rect(cx-56, top+8, 112, 122, WHITE, RULE)
        c = self.c
        c.saveState()
        c.setDash(2.2, 2)
        for sx in [cx-29, cx+29]:
            c.setStrokeColor(HexColor("#7793A9"))
            for y in (top+15, top+84):
                c.rect(sx-12, H-y-24, 24, 24, stroke=1, fill=0)
        c.setStrokeColor(HexColor(TEAL))
        c.setLineWidth(.9)
        c.rect(cx-16, H-top-79, 32, 35, stroke=1, fill=0)
        c.restoreState()
        self.text(cx, top+61, t("Goal", "落点"), 9, TEAL, True, 27, "center")
        self.cube(cx-29, top+96, left, 18, 18, True)
        self.cube(cx+29, top+96, right, 18, 18, True)
        for sx in [cx-29, cx+29]:
            self.line(sx, top+111, sx, top+122, MUTED)
        self.line(cx-29, top+116.5, cx+29, top+116.5, MUTED)
        self.rect(cx-19, top+111, 38, 11, WHITE)
        self.text(cx, top+116.5, "95 mm", 8.5, MUTED, True, 37, "center")

    def phrases(self, rows):
        t = self.t
        desc = t("Submit the Chinese text and observed color order only. English is a reading aid. Keep trial IDs, targets and answers out of both selectors.",
                 "两种方法只接收原始口令和实拍识别的左右色序。不要把轮次、摆位编号或答案传给模型。规则仅作对照，只有 GPT 选色通过复核并经现场确认后才可执行。")
        if self.translations_only:
            desc = "English translations only. Submit command_zh from the CSV and the observed color order. Keep IDs, targets and answers out of both selectors."
        self.head(2, t("Commands, layouts and scoring", "口令、摆位与分项统计"), desc)
        tw = SPAN-241
        cols = [42, 71, tw-113]
        self.table(67, cols, t(["Trial", "Type", "Command"], ["轮次", "口令类型", "固定口令原文"]), 8, 35.5, 23, True)
        kinds = {"direct": t("Direct", "直接指定"), "side": t("Position", "按位置选"),
                 "correction": t("Correction", "中途改口"), "negation": t("Exclusion", "排除一块")}
        for i, r in enumerate(rows):
            mid = 90 + 35.5 * (i+.5)
            self.text(LEFT+21, mid, r["trial"], 10.8, NAVY, True, 36, "center")
            self.text(LEFT+77.5, mid, kinds[r["category"]], 9.5, TEAL, True, 67, "center")
            x = LEFT+121
            if not self.translations_only:
                self.text(x, mid if self.zh else mid-6.65, r["command_zh"], 11.6 if self.zh else 10.1, INK, width=cols[2]-15)
            if not self.zh:
                self.text(x, mid if self.translations_only else mid+6.9, r["translation_en"], 9.4,
                          INK if self.translations_only else MUTED, width=cols[2]-15)
        x = LEFT + tw + 13
        self.rect(x, 67, 228, 23, TEAL)
        self.text(x+8, 78.5, t("Overhead view, schematic", "俯视摆位示意（非等比例）"), 10.2, WHITE, True, 212)
        self.diagram(x, 90, 228, "orange", "blue", "A / D")
        self.diagram(x, 235, 228, "blue", "orange", "B / C")
        self.text(LEFT, 391, t("Results by target", "按目标颜色统计"), 11.3, TEAL, True, 122)
        self.text(LEFT+130, 391,
                  t("Count one final result per ID for this policy. Score each selector, lift and placement separately.",
                    "同一策略下，每个编号只计一个最终结果。选色、夹起与放妥分别统计。"),
                  9.7, MUTED, width=SPAN-130)
        cols = [98, 193, 121, 121, 119]
        cols.append(SPAN-sum(cols))
        labels = t(["Target", "Layout IDs", "GPT correct", "Rule correct", "Target lifted", "Target placed"],
                   ["计分目标", "摆位编号", "GPT 选对", "规则选对", "夹起目标", "自主放妥"])
        self.table(404, cols, labels, 3, 27, 22)
        for i, color in enumerate(("blue", "orange", None)):
            ids = [r["trial"] for r in rows if color is None or r["target"] == color]
            y = 426 + 27 * (i + .5)
            name = t(["Blue", "Orange", "Total"], ["蓝块", "橙块", "合计"])[i]
            self.text(LEFT+cols[0]/2, y, name, 10.2, DYES.get(color, NAVY), True, cols[0]-10, "center")
            group = ", ".join(ids) if color else "C01 - C08"
            self.text(LEFT+cols[0]+cols[1]/2, y, group, 9.9, INK, i == 2, cols[1]-10, "center")
            x = LEFT + sum(cols[:2])
            for width in cols[2:]:
                self.line(x+width/2-24, y+5, x+width/2+3, y+5, MUTED, .6)
                self.text(x+width/2+9, y, f"/ {len(ids)}", 10, INK, i == 2)
                x += width
        self.footer([
          (t("Geometry", "尺寸"), t("The orange cube has 30 mm edges. Check the blue cube separately. Align cube edges with the mat at 0°. The 95 mm spacing is center to center.",
                                 "橙块边长 30 mm，蓝块边长另行核对。两块均按 0° 放置，边缘与垫子边缘平行。下排中心距 95 mm。")),
          (t("Pairs", "配对"), t("Restore the same layout before the second trial in each pair. Switch the requested target. Record the first attempt even if the arm changes cubes.",
                                "每对两轮，恢复相同摆位后改选另一块。中途换抓也要保留第一次尝试的颜色。"))],
          (t("Decision", "选色复核"), t("The rule is only a comparison. If the scene check fails or GPT selects the wrong cube, mark the trial blocked. Each run needs local confirmation.",
                                    "规则仅作对照。摆位复核未通过或 GPT 选错时，记录为拦截。每次执行前均须现场确认。")))
        self.c.showPage()

    def write(self, rows):
        self.field(rows)
        self.phrases(rows)
        self.c.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=["en", "zh"], default="en")
    parser.add_argument("--out", type=Path, default=ROOT / "rebuilt")
    parser.add_argument("--font", type=Path, help="A Chinese TrueType .ttf or .ttc file")
    parser.add_argument("--font-index", type=int, default=0)
    parser.add_argument("--translations-only", action="store_true", help="Only print English translations on page two")
    args = parser.parse_args()
    if args.lang == "zh" and args.translations_only:
        parser.error("--translations-only requires English output")
    rows = schedule()
    fonts(args.font, args.font_index, not args.translations_only)
    args.out.mkdir(exist_ok=True, parents=True)
    names = ["eight_trials.pdf", "eight_trials.csv"]
    if any((args.out / name).exists() for name in names):
        parser.error("Choose a fresh output directory to preserve any handwritten or edited logs.")
    Sheet(args.out / names[0], args.lang, args.translations_only).write(rows)
    logs(args.out, rows, args.lang)
    print(f"Created a two-page A4 PDF and one eight-row log in {args.out}")


if __name__ == "__main__":
    main()
