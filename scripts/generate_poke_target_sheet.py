"""Generate 1:1 exact-scale A4 vector target sheets (PDF + SVG) for Eye-in-Hand
Poke & Shoot calibration and verification (FOV ~10x10 mm, ~4 um/px).

Zero external dependencies: writes standard PDF 1.4 and SVG 1.1 directly using
exact millimeter-to-point conversion (1 mm = 72 / 25.4 pt).
"""

from __future__ import annotations

from pathlib import Path
import math

MM_TO_PT = 72.0 / 25.4
A4_W_MM = 210.0
A4_H_MM = 297.0
KAPPA = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0  # 0.5522847498


class VectorCanvas:
    """Dual PDF (origin bottom-left, pt) and SVG (origin top-left, mm) vector canvas.
    All public drawing APIs use millimeter coordinates with origin at TOP-LEFT of A4.
    """

    def __init__(self, width_mm: float = A4_W_MM, height_mm: float = A4_H_MM) -> None:
        self.w = width_mm
        self.h = height_mm
        self.pdf_ops: list[str] = []
        self.svg_els: list[str] = []

    def _px(self, x_mm: float) -> float:
        return x_mm * MM_TO_PT

    def _py(self, y_mm: float) -> float:
        return (self.h - y_mm) * MM_TO_PT

    def _pt(self, d_mm: float) -> float:
        return d_mm * MM_TO_PT

    def line(self, x1: float, y1: float, x2: float, y2: float, lw: float = 0.2, gray: float = 0.0) -> None:
        self.pdf_ops.append(
            f"{gray:.3f} G {self._pt(lw):.4f} w 0 J "
            f"{self._px(x1):.4f} {self._py(y1):.4f} m "
            f"{self._px(x2):.4f} {self._py(y2):.4f} l S"
        )
        c = int(round(gray * 255))
        self.svg_els.append(
            f'<line x1="{x1:.4f}" y1="{y1:.4f}" x2="{x2:.4f}" y2="{y2:.4f}" '
            f'stroke="rgb({c},{c},{c})" stroke-width="{lw:.4f}" stroke-linecap="butt"/>'
        )

    def rect(self, x: float, y: float, w: float, h: float, lw: float = 0.15, gray: float = 0.6, dashed: bool = False) -> None:
        dash_pdf = "[2 2] 0 d " if dashed else "[] 0 d "
        # PDF re takes bottom-left corner
        self.pdf_ops.append(
            f"q {dash_pdf}{gray:.3f} G {self._pt(lw):.4f} w "
            f"{self._px(x):.4f} {self._py(y + h):.4f} {self._pt(w):.4f} {self._pt(h):.4f} re S Q"
        )
        c = int(round(gray * 255))
        dash_svg = ' stroke-dasharray="0.7 0.7"' if dashed else ""
        self.svg_els.append(
            f'<rect x="{x:.4f}" y="{y:.4f}" width="{w:.4f}" height="{h:.4f}" '
            f'fill="none" stroke="rgb({c},{c},{c})" stroke-width="{lw:.4f}"{dash_svg}/>'
        )

    def _pdf_circle_path(self, cx: float, cy: float, r: float) -> str:
        x = self._px(cx)
        y = self._py(cy)
        rp = self._pt(r)
        k = rp * KAPPA
        return (
            f"{x + rp:.4f} {y:.4f} m "
            f"{x + rp:.4f} {y + k:.4f} {x + k:.4f} {y + rp:.4f} {x:.4f} {y + rp:.4f} c "
            f"{x - k:.4f} {y + rp:.4f} {x - rp:.4f} {y + k:.4f} {x - rp:.4f} {y:.4f} c "
            f"{x - rp:.4f} {y - k:.4f} {x - k:.4f} {y - rp:.4f} {x:.4f} {y - rp:.4f} c "
            f"{x + k:.4f} {y - rp:.4f} {x + rp:.4f} {y - k:.4f} {x + rp:.4f} {y:.4f} c h"
        )

    def ring(self, cx: float, cy: float, inner_d: float, outer_d: float, gray: float = 0.0) -> None:
        """Draw a solid circular ring with exact inner and outer diameters (mm)."""
        r_mid = 0.25 * (inner_d + outer_d)
        lw = 0.5 * (outer_d - inner_d)
        self.pdf_ops.append(
            f"{gray:.3f} G {self._pt(lw):.4f} w {self._pdf_circle_path(cx, cy, r_mid)} S"
        )
        c = int(round(gray * 255))
        self.svg_els.append(
            f'<circle cx="{cx:.4f}" cy="{cy:.4f}" r="{r_mid:.4f}" '
            f'fill="none" stroke="rgb({c},{c},{c})" stroke-width="{lw:.4f}"/>'
        )

    def circle_fill(self, cx: float, cy: float, diameter: float, gray: float = 0.0) -> None:
        r = 0.5 * diameter
        self.pdf_ops.append(f"{gray:.3f} g {self._pdf_circle_path(cx, cy, r)} f")
        c = int(round(gray * 255))
        self.svg_els.append(
            f'<circle cx="{cx:.4f}" cy="{cy:.4f}" r="{r:.4f}" fill="rgb({c},{c},{c})"/>'
        )

    def triangle_right(self, tip_x: float, tip_y: float, size: float = 0.7, gray: float = 0.0) -> None:
        """Small right-pointing solid triangle marking +X orientation."""
        x1, y1 = tip_x, tip_y
        x2, y2 = tip_x - size, tip_y - 0.5 * size
        x3, y3 = tip_x - size, tip_y + 0.5 * size
        self.pdf_ops.append(
            f"{gray:.3f} g "
            f"{self._px(x1):.4f} {self._py(y1):.4f} m "
            f"{self._px(x2):.4f} {self._py(y2):.4f} l "
            f"{self._px(x3):.4f} {self._py(y3):.4f} l h f"
        )
        c = int(round(gray * 255))
        self.svg_els.append(
            f'<polygon points="{x1:.4f},{y1:.4f} {x2:.4f},{y2:.4f} {x3:.4f},{y3:.4f}" '
            f'fill="rgb({c},{c},{c})"/>'
        )

    def text(self, x: float, y: float, content: str, size_pt: float = 8.0, bold: bool = False, gray: float = 0.0) -> None:
        font = "/F2" if bold else "/F1"
        escaped = content.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        self.pdf_ops.append(
            f"BT {font} {size_pt:.2f} Tf {gray:.3f} g "
            f"{self._px(x):.4f} {self._py(y):.4f} Td ({escaped}) Tj ET"
        )
        c = int(round(gray * 255))
        weight = "bold" if bold else "normal"
        # Convert pt to mm for SVG font-size
        size_mm = size_pt / MM_TO_PT
        safe = (
            content.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        self.svg_els.append(
            f'<text x="{x:.4f}" y="{y:.4f}" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="{size_mm:.3f}" font-weight="{weight}" fill="rgb({c},{c},{c})">{safe}</text>'
        )

    def draw_poke_target(
        self,
        cx: float,
        cy: float,
        inner_d: float,
        outer_d: float,
        tick_start_r: float,
        tick_end_r: float,
        tick_lw: float = 0.20,
        label: str | None = None,
        show_fov_box: bool = True,
    ) -> None:
        """Draw a hollow bullseye target designed for Poke & Shoot verification."""
        if show_fov_box:
            # Faint 10x10 mm FOV reference box (dashed light gray)
            self.rect(cx - 5.0, cy - 5.0, 10.0, 10.0, lw=0.12, gray=0.72, dashed=True)

        # Main black ring (center completely blank so pin indentation won't destroy the ring)
        self.ring(cx, cy, inner_d=inner_d, outer_d=outer_d, gray=0.0)

        # 4 outer crosshair ticks pointing to center (never entering the inner blank zone)
        self.line(cx - tick_end_r, cy, cx - tick_start_r, cy, lw=tick_lw, gray=0.0)
        self.line(cx + tick_start_r, cy, cx + tick_end_r, cy, lw=tick_lw, gray=0.0)
        self.line(cx, cy - tick_end_r, cx, cy - tick_start_r, lw=tick_lw, gray=0.0)
        self.line(cx, cy + tick_start_r, cx, cy + tick_end_r, lw=tick_lw, gray=0.0)

        # +X orientation triangle (outside ring, inside 10x10 mm FOV)
        self.triangle_right(cx + tick_end_r + 0.85, cy, size=0.65, gray=0.0)

        if label:
            self.text(cx - 4.6, cy - 3.9, label, size_pt=5.5, bold=True, gray=0.35)

    def save_pdf(self, path: Path, scale_x: float = 1.0, scale_y: float = 1.0) -> None:
        ops = list(self.pdf_ops)
        if scale_x != 1.0 or scale_y != 1.0:
            cx_pt = 0.5 * self.w * MM_TO_PT
            cy_pt = 0.5 * self.h * MM_TO_PT
            tx = (1.0 - scale_x) * cx_pt
            ty = (1.0 - scale_y) * cy_pt
            ops = [f"q {scale_x:.6f} 0 0 {scale_y:.6f} {tx:.4f} {ty:.4f} cm", *ops, "Q"]
        stream_data = ("\n".join(ops) + "\n").encode("ascii")
        objects: list[bytes] = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (
                f"<< /Type /Page /Parent 2 0 R "
                f"/MediaBox [0 0 {self.w * MM_TO_PT:.4f} {self.h * MM_TO_PT:.4f}] "
                f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> "
                f"/Contents 6 0 R >>"
            ).encode("ascii"),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
            f"<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"endstream",
        ]

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = [0]
        for idx, obj in enumerate(objects, start=1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("ascii"))
            out.extend(obj)
            out.extend(b"\nendobj\n")

        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))

        out.extend(
            (
                f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
                f"startxref\n{xref_pos}\n%%EOF\n"
            ).encode("ascii")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(out))

    def save_svg(self, path: Path) -> None:
        svg = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}mm" height="{self.h}mm" '
            f'viewBox="0 0 {self.w} {self.h}">',
            f'<rect x="0" y="0" width="{self.w}" height="{self.h}" fill="white"/>',
            *self.svg_els,
            "</svg>",
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(svg), encoding="utf-8")


def build_sheet() -> VectorCanvas:
    c = VectorCanvas(A4_W_MM, A4_H_MM)

    # Header
    c.text(14, 15, "EYE-IN-HAND POKE & SHOOT VERIFICATION TARGET SHEET (A4 1:1)", size_pt=12, bold=True)
    c.text(
        14,
        20.5,
        "Designed for FOV ~10x10 mm (~4 um/px). PRINT AT 100% ACTUAL SIZE (NO FIT TO PAGE), 1200 DPI, PURE BLACK (TONER SAVE OFF).",
        size_pt=7.5,
        gray=0.15,
    )
    c.text(
        14,
        25.0,
        "Usage: Stick flat on rigid plate. Fit ring center = A; poke blank center with pin -> shoot back -> fit dent center = B; Error = B - A.",
        size_pt=7.2,
        gray=0.25,
    )
    c.line(14, 27.5, 196, 27.5, lw=0.35, gray=0.0)

    # ------------------------------------------------------------------
    # Section A: Main Poke & Shoot Hollow Bullseye Targets (5 cols x 4 rows = 20 targets)
    # Inner blank ID = 2.0 mm (safe for up to +/-0.8 mm initial offset error)
    # Ring OD = 3.2 mm (0.6 mm width = ~150 px), Crosshair to 7.6 mm, dashed box = 10x10 mm FOV
    # Pitch = 18.0 mm (easy to cut out or use as array)
    # ------------------------------------------------------------------
    c.text(
        14,
        34,
        "SECTION A: STANDARD POKE TARGETS (Ring ID 2.0 / OD 3.2 mm | 10x10 mm FOV box | Pitch 18 mm)",
        size_pt=8.0,
        bold=True,
    )
    start_x, start_y = 24.0, 46.0
    pitch_a = 18.0
    cols_a, rows_a = 10, 4
    for r in range(rows_a):
        for col in range(cols_a):
            cx = start_x + col * pitch_a
            cy = start_y + r * pitch_a
            lbl = f"A{r + 1}-{col + 1}"
            c.draw_poke_target(
                cx,
                cy,
                inner_d=2.0,
                outer_d=3.2,
                tick_start_r=2.1,
                tick_end_r=3.8,
                tick_lw=0.22,
                label=lbl,
                show_fov_box=True,
            )

    # ------------------------------------------------------------------
    # Section B: Fine / Small-Aperture Targets (10 cols x 2 rows = 20 targets)
    # Ring ID = 1.0 mm / OD = 1.8 mm (0.4 mm width = ~100 px)
    # For fine verification after offset error < 0.2 mm
    # ------------------------------------------------------------------
    c.text(
        14,
        121,
        "SECTION B: FINE POKE & SHOOT TARGETS  (Ring ID 1.0 mm / OD 1.8 mm | Blank Center 1.0 mm | For post-calibration fine checks)",
        size_pt=8.0,
        bold=True,
    )
    start_y_b = 132.0
    for r in range(2):
        for col in range(10):
            cx = start_x + col * pitch_a
            cy = start_y_b + r * pitch_a
            lbl = f"B{r + 1}-{col + 1}"
            c.draw_poke_target(
                cx,
                cy,
                inner_d=1.0,
                outer_d=1.8,
                tick_start_r=1.35,
                tick_end_r=3.2,
                tick_lw=0.18,
                label=lbl,
                show_fov_box=True,
            )

    # ------------------------------------------------------------------
    # Section C: 4-Corner + Center Workspace Accuracy Check Array (80 x 60 mm span)
    # Keep uncut on one sheet to compare bias across workspace corners vs center.
    # NOTE: Printer scaling error (~0.5%) affects inter-target distance, NOT single-target A vs B!
    # ------------------------------------------------------------------
    c.text(
        14,
        171,
        "SECTION C: MULTI-ZONE ARRAY (Pitch 25 mm, 100x50 mm)",
        size_pt=8.0,
        bold=True,
    )
    c.rect(14, 174, 120, 74, lw=0.2, gray=0.45, dashed=False)
    cx0_c, cy0_c = 24.0, 186.0
    for r in range(3):
        for col in range(5):
            cx = cx0_c + col * 25.0
            cy = cy0_c + r * 25.0
            c.draw_poke_target(
                cx,
                cy,
                inner_d=2.0,
                outer_d=3.2,
                tick_start_r=2.1,
                tick_end_r=3.8,
                tick_lw=0.22,
                label=f"C{r + 1}-{col + 1}",
                show_fov_box=True,
            )

    # ------------------------------------------------------------------
    # Section D: Stage-1 Solid Dots (NO POKE - for 9-point Jacobian & Stage-1 move check)
    # ------------------------------------------------------------------
    c.text(
        142,
        171,
        "SECTION D: STAGE-1 DOTS (NO POKE)",
        size_pt=8.0,
        bold=True,
    )
    c.rect(142, 174, 54, 74, lw=0.2, gray=0.45, dashed=False)
    dot_specs = [
        ("D1.0", 1.0, 156.0, 188.0),
        ("D1.5", 1.5, 182.0, 188.0),
        ("D2.0", 2.0, 156.0, 212.0),
        ("D3.0", 3.0, 182.0, 212.0),
        ("D2.0", 2.0, 156.0, 236.0),
        ("D1.0", 1.0, 182.0, 236.0),
    ]
    for lbl, diam, x, y in dot_specs:
        c.rect(x - 5.0, y - 5.0, 10.0, 10.0, lw=0.12, gray=0.72, dashed=True)
        c.circle_fill(x, y, diam, gray=0.0)
        c.text(x - 4.5, y - 3.8, f"{lbl}mm", size_pt=5.5, bold=True, gray=0.35)

    # ------------------------------------------------------------------
    # Section E: Print Scale Verification Rulers (100.0 mm X, 30.0 mm Y)
    # ------------------------------------------------------------------
    c.text(
        14,
        259,
        "SECTION E: PRINT SCALE CHECK (Measure with caliper after printing: must be 100.0 mm +/- 0.5 mm)",
        size_pt=7.8,
        bold=True,
    )
    rx, ry = 14.0, 272.0
    c.line(rx, ry, rx + 100.0, ry, lw=0.3, gray=0.0)
    for mm in range(0, 101, 5):
        h = 5.0 if mm % 10 == 0 else 2.5
        c.line(rx + mm, ry - h, rx + mm, ry, lw=0.25 if mm % 10 == 0 else 0.15, gray=0.0)
        if mm % 20 == 0:
            c.text(rx + mm - 2.0, ry + 4.0, f"{mm}", size_pt=6.5, gray=0.0)
    c.text(rx + 103.0, ry + 1.0, "100.0 mm (X)", size_pt=7.0, bold=True)

    # Vertical 25 mm ruler on right
    vx, vy = 158.0, 257.0
    c.line(vx, vy, vx, vy + 25.0, lw=0.3, gray=0.0)
    for mm in range(0, 26, 5):
        w = 4.0 if mm % 10 == 0 else 2.0
        c.line(vx, vy + mm, vx + w, vy + mm, lw=0.25 if mm % 10 == 0 else 0.15, gray=0.0)
    c.text(vx + 6.0, vy + 14.0, "25.0 mm (Y)", size_pt=7.0, bold=True)

    c.text(
        14,
        286,
        "TIP: Stick black tape/card underneath white paper -> pin punctures white layer to expose high-contrast black dot at center.",
        size_pt=7.2,
        gray=0.2,
    )
    return c


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate A4 1:1 or pre-scaled Poke & Shoot target PDF/SVG.")
    parser.add_argument("--measured-x", type=float, default=100.0, help="Measured printed length of 100 mm X ruler (mm)")
    parser.add_argument("--measured-y", type=float, default=None, help="Measured printed length of 25 mm Y ruler (mm); defaults to same ratio as X")
    parser.add_argument("--suffix", type=str, default="", help="Optional output filename suffix")
    args = parser.parse_args()

    sx = 100.0 / args.measured_x
    sy = (25.0 / args.measured_y) if args.measured_y is not None else sx

    root = Path(__file__).resolve().parent.parent
    out_dir = root / "artifacts" / "calibration_targets"
    canvas = build_sheet()
    if sx != 1.0 or sy != 1.0:
        canvas.text(
            14,
            9.5,
            f"PRE-SCALED FOR USB PRINT: scaleX={sx:.5f} (100/{args.measured_x:g}), scaleY={sy:.5f}",
            size_pt=7.5,
            bold=True,
            gray=0.0,
        )
    pdf_path = out_dir / f"poke_shoot_target_A4_10mmFOV{args.suffix}.pdf"
    svg_path = out_dir / f"poke_shoot_target_A4_10mmFOV{args.suffix}.svg"
    canvas.save_pdf(pdf_path, scale_x=sx, scale_y=sy)
    canvas.save_svg(svg_path)
    print(f"Generated: {pdf_path} ({pdf_path.stat().st_size} bytes) [sx={sx:.5f}, sy={sy:.5f}]")
    print(f"Generated: {svg_path} ({svg_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
