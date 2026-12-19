#!/usr/bin/env python3
"""Phase 0 extraction script for Untitled2.ipynb.

Inspects every cell in /content/drive/MyDrive/Colab Notebooks/Untitled2.ipynb,
extracts each code cell verbatim into archive/legacy_experiments/<name>.py,
checks Python syntax via ast.parse, and writes text-only outputs (no base64
images) to archive/legacy_outputs/untitled2_outputs.txt.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

NOTEBOOK_PATH = Path("/content/drive/MyDrive/Colab Notebooks/Untitled2.ipynb")
REPO_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = REPO_ROOT / "archive" / "legacy_experiments"
OUTPUTS_DIR = REPO_ROOT / "archive" / "legacy_outputs"
OUTPUTS_TXT = OUTPUTS_DIR / "untitled2_outputs.txt"

CELL_FILENAMES: dict[int, str] = {
    0: "cell_00_synapse_exp001_lif_neuron.py",
    1: "cell_01_synapse_exp002_multi_neuron.py",
    2: "cell_02_synapse_exp003_stdp.py",
    3: "cell_03_synapse_exp004_stdp_network.py",
    4: "cell_04_synapse_exp005_weight_stability.py",
    5: "cell_05_synapse_exp006_ane.py",
    6: "cell_06_synapse_exp007_structural_plasticity.py",
    7: "cell_07_synapse_exp008_pruning_optimization.py",
    8: "cell_08_synapse_exp009_forgetting.py",
    9: "cell_09_synapse_exp010_population_growth.py",
    10: "cell_10_synapse_exp010b_resource_constrained_growth.py",
    11: "cell_11_synapse_exp010c_a_lif_calibration.py",
    12: "cell_12_synapse_exp010c_a2_lif_calibration_corrected.py",
    13: "cell_13_synapse_exp010c_b_recognition_robustness.py",
    14: "cell_14_synapse_exp010c_c_recognition_decision.py",
    15: "cell_15_synapse_exp010c_d_false_acceptance_saturation.py",
    16: "cell_16_synapse_exp010c_e_temporal_resolution.py",
    17: "cell_17_synapse_exp010c_f_temporal_vs_spike_count.py",
    18: "cell_18_synapse_exp010b_r_growth_validation_corrected.py",
    19: "cell_19_synapse_exp010b_s_multiseed_growth.py",
    20: "cell_20_synapse_exp011a_signal_propagation.py",
    21: "cell_21_synapse_exp011b_weight_sensitivity.py",
    22: "cell_22_synapse_exp011c_activity_dependent_learning.py",
    23: "cell_23_synapse_unified_exp002_architecture.py",
    24: "cell_24_nie_exp001_recurrent_core.py",
    25: "cell_25_nie_exp002_learning_stability.py",
    26: "cell_26_nie_exp002r_controlled_learning.py",
    27: "cell_27_nie_exp003_sequence_delayed_recall.py",
    28: "cell_28_nie_exp004_persistent_memory.py",
    29: "cell_29_nie_exp004r_core_activation_memory.py",
    30: "cell_30_nie_exp004s_observability_homeostasis.py",
    31: "cell_31_nie_exp005_integrated_validation.py",
    32: "cell_32_nie_exp006_integrated_learning_memory.py",
    33: "cell_33_nie_core_v1_pytorch.py",
    34: "cell_34_nie_batch2_v1_22tests.py",
    35: "cell_35_nie_batch2_v2_29tests.py",
}

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def to_text(val: str | list[str]) -> str:
    if isinstance(val, list):
        return "".join(val)
    return str(val)


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def main() -> None:
    if not NOTEBOOK_PATH.exists():
        raise FileNotFoundError(f"Notebook not found: {NOTEBOOK_PATH}")

    raw_bytes = NOTEBOOK_PATH.read_bytes()
    nb_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    nb = json.loads(raw_bytes.decode("utf-8"))
    cells = nb.get("cells", [])

    if len(cells) != len(CELL_FILENAMES):
        raise ValueError(
            f"Expected {len(CELL_FILENAMES)} cells, found {len(cells)} in {NOTEBOOK_PATH}"
        )

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    output_sections: list[str] = [
        "=" * 80,
        f"SOURCE: {NOTEBOOK_PATH}",
        f"SIZE_BYTES: {len(raw_bytes)}",
        f"SHA256: {nb_sha256}",
        f"NBFORMAT: {nb.get('nbformat')}.{nb.get('nbformat_minor')}",
        f"TOTAL_CELLS: {len(cells)}",
        "NOTE: Text-only outputs extracted. All image/* (base64) payloads stripped.",
        "=" * 80,
        "",
    ]

    total_images_stripped = 0
    total_image_b64_bytes = 0
    syntax_failures: list[tuple[int, str]] = []
    inventory: list[dict[str, object]] = []

    for idx, cell in enumerate(cells):
        ctype = cell.get("cell_type", "unknown")
        ec = cell.get("execution_count")
        src = to_text(cell.get("source", ""))
        src_norm = src if src.endswith("\n") else src + "\n"
        src_lines = src.splitlines()
        src_sha256 = hashlib.sha256(src_norm.encode("utf-8")).hexdigest()

        fname = CELL_FILENAMES[idx]
        if ctype != "code":
            raise ValueError(f"Unexpected non-code cell at index {idx}: {ctype}")

        # Verify Python syntax without executing
        syntax_ok = True
        try:
            ast.parse(src_norm, filename=fname)
        except SyntaxError as exc:
            syntax_ok = False
            syntax_failures.append((idx, f"{exc.msg} (line {exc.lineno})"))

        out_py = EXPERIMENTS_DIR / fname
        out_py.write_text(src_norm, encoding="utf-8")

        cell_images = 0
        cell_img_b64 = 0
        cell_errors = 0
        cell_text_parts: list[str] = []

        for out_idx, out in enumerate(cell.get("outputs", [])):
            ot = out.get("output_type", "unknown")
            if ot == "stream":
                stream_name = out.get("name", "stdout")
                txt = strip_ansi(to_text(out.get("text", "")))
                cell_text_parts.append(f"--- [output {out_idx} | stream:{stream_name}] ---")
                cell_text_parts.append(txt.rstrip("\n"))
            elif ot in ("display_data", "execute_result"):
                data = out.get("data", {})
                if "text/plain" in data:
                    txt = strip_ansi(to_text(data["text/plain"]))
                    cell_text_parts.append(f"--- [output {out_idx} | {ot}:text/plain] ---")
                    cell_text_parts.append(txt.rstrip("\n"))
                for mime, payload in data.items():
                    if mime.startswith("image/"):
                        b64_len = len(to_text(payload))
                        cell_images += 1
                        cell_img_b64 += b64_len
                        total_images_stripped += 1
                        total_image_b64_bytes += b64_len
                        cell_text_parts.append(
                            f"[STRIPPED {mime} payload: {b64_len} base64 chars]"
                        )
            elif ot == "error":
                cell_errors += 1
                ename = out.get("ename", "Error")
                evalue = out.get("evalue", "")
                tb = "\n".join(strip_ansi(line) for line in out.get("traceback", []))
                cell_text_parts.append(f"--- [output {out_idx} | error:{ename}] ---")
                cell_text_parts.append(f"{ename}: {evalue}")
                if tb:
                    cell_text_parts.append(tb.rstrip("\n"))
            else:
                cell_text_parts.append(f"--- [output {out_idx} | unhandled:{ot}] ---")

        cell_out_text = "\n".join(cell_text_parts)
        output_sections.extend(
            [
                "=" * 80,
                f"CELL {idx:02d} | {fname} | execution_count={ec} | lines={len(src_lines)} | images_stripped={cell_images} | errors={cell_errors}",
                "=" * 80,
                cell_out_text if cell_out_text else "[no outputs]",
                "",
            ]
        )

        # Extract any SEED / SEEDS hints lightly for reporting
        seed_hits = re.findall(r"(?m)^\s*(?:np\.random\.seed\(([^)]+)\)|SEEDS?\s*=\s*([^\n#]+))", src)
        seeds_repr = "; ".join(a or b.strip() for a, b in seed_hits[:3])

        inventory.append(
            {
                "cell": idx,
                "file": fname,
                "lines": len(src_lines),
                "chars": len(src_norm),
                "sha256_12": src_sha256[:12],
                "syntax_ok": syntax_ok,
                "ec": ec,
                "images_stripped": cell_images,
                "image_b64_chars": cell_img_b64,
                "errors": cell_errors,
                "text_chars": len(cell_out_text),
                "seeds": seeds_repr,
            }
        )

    OUTPUTS_TXT.write_text("\n".join(output_sections) + "\n", encoding="utf-8")

    # Safety assertion: ensure no raw base64 PNG prefix leaked into output file
    written = OUTPUTS_TXT.read_text(encoding="utf-8")
    has_png_b64 = "iVBORw0KGgo" in written
    has_data_uri = "data:image/" in written

    print(f"Notebook: {NOTEBOOK_PATH} ({len(raw_bytes)} bytes, sha256={nb_sha256})")
    print(f"Extracted {len(inventory)} Python files -> {EXPERIMENTS_DIR}")
    print(
        f"Wrote text-only outputs ({len(written)} chars, {OUTPUTS_TXT.stat().st_size} bytes) -> {OUTPUTS_TXT}"
    )
    print(
        f"Images stripped: {total_images_stripped} ({total_image_b64_bytes} base64 chars)"
    )
    print(
        f"Base64 leak check: iVBORw0KGgo={has_png_b64}, data:image/={has_data_uri}"
    )
    print(f"Syntax failures: {len(syntax_failures)}")
    for idx, msg in syntax_failures:
        print(f"  Cell {idx:02d}: {msg}")

    print("\n--- CELL SUMMARY ---")
    for row in inventory:
        print(
            f"[{row['cell']:02d}] {row['file']:56s} lines={row['lines']:4d} "
            f"sha={row['sha256_12']} syn={'OK' if row['syntax_ok'] else 'ERR'} "
            f"ec={str(row['ec']):4s} img={row['images_stripped']} err={row['errors']} "
            f"out={row['text_chars']:5d}c seeds={row['seeds']}"
        )


if __name__ == "__main__":
    main()
