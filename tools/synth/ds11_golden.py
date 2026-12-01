"""Generate the 55-case synthetic DS-11 golden dataset (13 base + 36 variants + 6 QC)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

BG_COLOR = (205, 205, 200)
LEAF_COLOR = (90, 125, 65)
LESION_COLOR = (145, 88, 42)


@dataclass(frozen=True)
class GoldenCase:
    """Single synthetic test fixture with expected contract assertions."""

    case_id: str
    category: str
    rgb: np.ndarray
    expected_status: str
    expected_grade: str | None = None
    min_lesion_count: int | None = None
    max_lesion_count: int | None = None
    required_qc_flags: tuple[str, ...] = ()
    expected_work_size: tuple[int, int] | None = None


def _draw_leaf_canvas(
    width: int = 256,
    height: int = 256,
    *,
    bg: tuple[int, int, int] = BG_COLOR,
    leaf: tuple[int, int, int] = LEAF_COLOR,
    center: tuple[float, float] | None = None,
    axes: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.full((height, width, 3), bg, dtype=np.uint8)
    cx = width / 2.0 if center is None else center[0]
    cy = height / 2.0 if center is None else center[1]
    rx = width * 0.28 if axes is None else axes[0]
    ry = height * 0.34 if axes is None else axes[1]
    yy, xx = np.ogrid[:height, :width]
    mask = ((xx - cx) ** 2) / (rx**2) + ((yy - cy) ** 2) / (ry**2) <= 1.0
    rgb[mask] = leaf
    return rgb, mask


def _paint_disk(
    rgb: np.ndarray,
    leaf_mask: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    color: tuple[int, int, int] = LESION_COLOR,
) -> None:
    h, w = rgb.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    disk = leaf_mask & (((xx - cx) ** 2 + (yy - cy) ** 2) <= radius**2)
    rgb[disk] = color


def _make_base_cases() -> list[GoldenCase]:
    cases: list[GoldenCase] = []

    no_leaf = np.full((256, 256, 3), BG_COLOR, dtype=np.uint8)
    cases.append(GoldenCase("base_01_no_leaf", "base", no_leaf, expected_status="no_leaf"))

    healthy, _ = _draw_leaf_canvas()
    cases.append(
        GoldenCase(
            "base_02_healthy_g0",
            "base",
            healthy,
            expected_status="ok",
            expected_grade="G0",
            min_lesion_count=0,
            max_lesion_count=0,
        )
    )

    g1, g1_mask = _draw_leaf_canvas()
    _paint_disk(g1, g1_mask, 128, 128, 12.5)
    cases.append(
        GoldenCase(
            "base_03_g1_single",
            "base",
            g1,
            expected_status="ok",
            expected_grade="G1",
            min_lesion_count=1,
            max_lesion_count=1,
        )
    )

    g2, g2_mask = _draw_leaf_canvas()
    _paint_disk(g2, g2_mask, 128, 128, 22.0)
    cases.append(
        GoldenCase(
            "base_04_g2_single",
            "base",
            g2,
            expected_status="ok",
            expected_grade="G2",
            min_lesion_count=1,
            max_lesion_count=1,
        )
    )

    g3, g3_mask = _draw_leaf_canvas()
    _paint_disk(g3, g3_mask, 128, 128, 35.0)
    cases.append(
        GoldenCase(
            "base_05_g3_single",
            "base",
            g3,
            expected_status="ok",
            expected_grade="G3",
            min_lesion_count=1,
            max_lesion_count=1,
        )
    )

    g4, g4_mask = _draw_leaf_canvas()
    _paint_disk(g4, g4_mask, 128, 128, 52.0)
    cases.append(
        GoldenCase(
            "base_06_g4_single",
            "base",
            g4,
            expected_status="ok",
            expected_grade="G4",
            min_lesion_count=1,
            max_lesion_count=1,
        )
    )

    m2, m2_mask = _draw_leaf_canvas()
    _paint_disk(m2, m2_mask, 110, 100, 12.0)
    _paint_disk(m2, m2_mask, 146, 155, 12.0)
    cases.append(
        GoldenCase(
            "base_07_multi_2",
            "base",
            m2,
            expected_status="ok",
            min_lesion_count=2,
            max_lesion_count=2,
        )
    )

    m3, m3_mask = _draw_leaf_canvas()
    for cx, cy in ((110, 92), (146, 125), (112, 162)):
        _paint_disk(m3, m3_mask, cx, cy, 11.0)
    cases.append(
        GoldenCase(
            "base_08_multi_3",
            "base",
            m3,
            expected_status="ok",
            min_lesion_count=3,
            max_lesion_count=3,
        )
    )

    m5, m5_mask = _draw_leaf_canvas()
    for cx, cy in ((108, 76), (146, 86), (112, 128), (148, 144), (118, 178)):
        _paint_disk(m5, m5_mask, cx, cy, 8.0)
    cases.append(
        GoldenCase(
            "base_09_multi_5",
            "base",
            m5,
            expected_status="ok",
            min_lesion_count=5,
            max_lesion_count=5,
        )
    )

    edge, edge_mask = _draw_leaf_canvas()
    _paint_disk(edge, edge_mask, 178, 88, 22.0)
    cases.append(
        GoldenCase(
            "base_10_edge_brown",
            "base",
            edge,
            expected_status="ok",
            min_lesion_count=1,
        )
    )

    speck, speck_mask = _draw_leaf_canvas()
    speck[127:129, 127:129] = LESION_COLOR
    assert speck_mask[128, 128]
    cases.append(
        GoldenCase(
            "base_11_tiny_speck_filtered",
            "base",
            speck,
            expected_status="ok",
            expected_grade="G0",
            min_lesion_count=0,
            max_lesion_count=0,
        )
    )

    glare, glare_mask = _draw_leaf_canvas()
    _paint_disk(glare, glare_mask, 128, 128, 12.0, color=(252, 252, 252))
    cases.append(
        GoldenCase(
            "base_12_specular_ignored",
            "base",
            glare,
            expected_status="ok",
            expected_grade="G0",
            min_lesion_count=0,
            max_lesion_count=0,
        )
    )

    odd_rgb, odd_mask = _draw_leaf_canvas(width=257, height=193)
    _paint_disk(odd_rgb, odd_mask, 128, 96, 16.0)
    cases.append(
        GoldenCase(
            "base_13_odd_257x193",
            "base",
            odd_rgb,
            expected_status="ok",
            min_lesion_count=1,
            expected_work_size=(257, 193),
        )
    )
    return cases


def _make_variant_cases(bases: list[GoldenCase]) -> list[GoldenCase]:
    selected_indices = (1, 2, 3, 4, 6, 7)
    rng = np.random.default_rng(20261127)
    variants: list[GoldenCase] = []
    for base_idx in selected_indices:
        base = bases[base_idx]
        src = base.rgb
        variants.append(
            GoldenCase(
                f"var_{base.case_id}_rot90",
                "variant",
                np.ascontiguousarray(np.rot90(src, 1)),
                expected_status=base.expected_status,
                expected_grade=base.expected_grade,
                min_lesion_count=base.min_lesion_count,
                max_lesion_count=base.max_lesion_count,
            )
        )
        variants.append(
            GoldenCase(
                f"var_{base.case_id}_rot180",
                "variant",
                np.ascontiguousarray(np.rot90(src, 2)),
                expected_status=base.expected_status,
                expected_grade=base.expected_grade,
                min_lesion_count=base.min_lesion_count,
                max_lesion_count=base.max_lesion_count,
            )
        )
        variants.append(
            GoldenCase(
                f"var_{base.case_id}_fliph",
                "variant",
                np.ascontiguousarray(np.fliplr(src)),
                expected_status=base.expected_status,
                expected_grade=base.expected_grade,
                min_lesion_count=base.min_lesion_count,
                max_lesion_count=base.max_lesion_count,
            )
        )
        plus10 = np.clip(np.rint(src.astype(np.float64) * 1.10), 0, 255).astype(np.uint8)
        variants.append(
            GoldenCase(
                f"var_{base.case_id}_exp_plus10",
                "variant",
                plus10,
                expected_status=base.expected_status,
            )
        )
        minus10 = np.clip(np.rint(src.astype(np.float64) * 0.90), 0, 255).astype(np.uint8)
        variants.append(
            GoldenCase(
                f"var_{base.case_id}_exp_minus10",
                "variant",
                minus10,
                expected_status=base.expected_status,
            )
        )
        noise = rng.normal(0.0, 2.0, size=src.shape)
        noisy = np.clip(np.rint(src.astype(np.float64) + noise), 0, 255).astype(np.uint8)
        variants.append(
            GoldenCase(
                f"var_{base.case_id}_gaussian_noise",
                "variant",
                noisy,
                expected_status=base.expected_status,
            )
        )
    return variants


def _make_qc_cases() -> list[GoldenCase]:
    qc_cases: list[GoldenCase] = []

    sharp, sharp_mask = _draw_leaf_canvas()
    _paint_disk(sharp, sharp_mask, 128, 128, 18.0)
    blurred = cv2.GaussianBlur(sharp, (15, 15), sigmaX=7.0)
    qc_cases.append(
        GoldenCase("qc_01_blur", "qc", blurred, expected_status="ok", required_qc_flags=("BLUR",))
    )

    overexp, overexp_mask = _draw_leaf_canvas()
    _paint_disk(overexp, overexp_mask, 128, 128, 30.0, color=(253, 253, 253))
    qc_cases.append(
        GoldenCase(
            "qc_02_overexp",
            "qc",
            overexp,
            expected_status="ok",
            required_qc_flags=("OVEREXP", "SPECULAR"),
        )
    )

    low_chroma, _ = _draw_leaf_canvas(bg=(30, 30, 30), leaf=(112, 115, 112))
    qc_cases.append(
        GoldenCase(
            "qc_03_low_chroma",
            "qc",
            low_chroma,
            expected_status="ok",
            required_qc_flags=("LOW_CHROMA",),
        )
    )

    specular_only, spec_mask = _draw_leaf_canvas()
    _paint_disk(specular_only, spec_mask, 128, 128, 22.0, color=(246, 246, 246))
    qc_cases.append(
        GoldenCase(
            "qc_04_specular",
            "qc",
            specular_only,
            expected_status="ok",
            required_qc_flags=("SPECULAR",),
        )
    )

    multi_rgb = np.full((256, 256, 3), BG_COLOR, dtype=np.uint8)
    yy, xx = np.ogrid[:256, :256]
    leaf1 = ((xx - 68) ** 2) / (36.0**2) + ((yy - 128) ** 2) / (68.0**2) <= 1.0
    leaf2 = ((xx - 190) ** 2) / (34.0**2) + ((yy - 128) ** 2) / (66.0**2) <= 1.0
    multi_rgb[leaf1 | leaf2] = LEAF_COLOR
    qc_cases.append(
        GoldenCase(
            "qc_05_multi_leaf",
            "qc",
            multi_rgb,
            expected_status="ok",
            required_qc_flags=("MULTI_LEAF",),
        )
    )

    border_rgb, _ = _draw_leaf_canvas(center=(128.0, 22.0), axes=(52.0, 60.0))
    qc_cases.append(
        GoldenCase(
            "qc_06_touches_border",
            "qc",
            border_rgb,
            expected_status="ok",
            required_qc_flags=("LEAF_TOUCHES_BORDER",),
        )
    )
    return qc_cases


def build_ds11_cases() -> list[GoldenCase]:
    """Build and verify the exact 55 synthetic DS-11 test cases."""
    bases = _make_base_cases()
    variants = _make_variant_cases(bases)
    qc = _make_qc_cases()
    all_cases = [*bases, *variants, *qc]
    if len(all_cases) != 55:
        raise AssertionError(f"Expected 55 DS-11 cases, got {len(all_cases)}")
    return all_cases
