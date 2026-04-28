from __future__ import annotations

import copy
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET


WORKSPACE = Path(__file__).resolve().parent
SOURCE_MD = WORKSPACE / "UNAUTHORIZED_DRONE_DETECTION_FINAL_REPORT.md"
REFERENCE_DOCX = Path(
    "/Users/admin36/Library/Containers/net.whatsapp.WhatsApp/Data/tmp/documents/AF738232-1A03-4D84-A5A3-4558D7D23A81/Machine_Learning_Report.docx"
)
OUTPUT_DOCX = WORKSPACE / "UNAUTHORIZED_DRONE_DETECTION_TEMPLATE_MATCHED.docx"

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
ET.register_namespace("w", NS["w"])


def run_pandoc(temp_docx: Path) -> None:
    subprocess.run(
        [
            "pandoc",
            str(SOURCE_MD),
            f"--reference-doc={REFERENCE_DOCX}",
            "-o",
            str(temp_docx),
        ],
        check=True,
        cwd=WORKSPACE,
    )


def paragraph_text(element: ET.Element) -> str:
    texts = [node.text or "" for node in element.findall(".//w:t", NS)]
    return " ".join(part.strip() for part in texts if part and part.strip()).strip()


def set_paragraph_text(element: ET.Element, value: str) -> None:
    text_nodes = element.findall(".//w:t", NS)
    if not text_nodes:
        return
    text_nodes[0].text = value
    text_nodes[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    for node in text_nodes[1:]:
        node.text = ""


def replace_first_matching_paragraph(elements: list[ET.Element], old_text: str, new_text: str) -> None:
    for element in elements:
        if paragraph_text(element) == old_text:
            set_paragraph_text(element, new_text)
            return
    raise ValueError(f"Could not find paragraph text: {old_text}")


def set_font_size(element: ET.Element, size: str) -> None:
    for node in element.findall(".//w:sz", NS) + element.findall(".//w:szCs", NS):
        node.set(f"{{{NS['w']}}}val", size)


def normalize_centered_name_paragraph(element: ET.Element) -> None:
    p_pr = element.find("w:pPr", NS)
    if p_pr is None:
        return

    ind = p_pr.find("w:ind", NS)
    if ind is None:
        ind = ET.SubElement(p_pr, f"{{{NS['w']}}}ind")
    ind.set(f"{{{NS['w']}}}left", "426")
    ind.set(f"{{{NS['w']}}}right", "0")
    ind.set(f"{{{NS['w']}}}firstLine", "0")

    jc = p_pr.find("w:jc", NS)
    if jc is None:
        jc = ET.SubElement(p_pr, f"{{{NS['w']}}}jc")
    jc.set(f"{{{NS['w']}}}val", "center")


def ensure_page_break_before(element: ET.Element) -> None:
    p_pr = element.find("w:pPr", NS)
    if p_pr is None:
        p_pr = ET.Element(f"{{{NS['w']}}}pPr")
        element.insert(0, p_pr)
    page_break = p_pr.find("w:pageBreakBefore", NS)
    if page_break is None:
        page_break = ET.SubElement(p_pr, f"{{{NS['w']}}}pageBreakBefore")
    page_break.set(f"{{{NS['w']}}}val", "1")


def make_page_break_paragraph() -> ET.Element:
    paragraph = ET.Element(f"{{{NS['w']}}}p")
    run = ET.SubElement(paragraph, f"{{{NS['w']}}}r")
    br = ET.SubElement(run, f"{{{NS['w']}}}br")
    br.set(f"{{{NS['w']}}}type", "page")
    return paragraph


def build_cover(sample_body_children: list[ET.Element]) -> list[ET.Element]:
    cover = [copy.deepcopy(element) for element in sample_body_children[:22]]

    replace_first_matching_paragraph(cover, "NEUROFUSION-PD", "UNAUTHORIZED DRONE DETECTION")
    replace_first_matching_paragraph(
        cover,
        "Early Detection and Classification of Parkinson’s Disease",
        "Real-Time Identification of Drone, Bird, and Airplane Objects Using YOLOv8",
    )
    replace_first_matching_paragraph(
        cover,
        "M MOUKTHIKA[RA2311003010065] GURUGUNTLA SAI RENUKA [RA2311003010085]",
        "ABHISHEK LAXMAN SINGH [RA2311003010759]",
    )
    replace_first_matching_paragraph(
        cover,
        "NALIN VIJAYVARGIYA [RA2311003010109] DACHAPALLI BHAVASHESH [RA2311003010117]",
        "B. VARUN KARTHIK [RA2311003010789]",
    )

    # Add a third student line by cloning the second student paragraph.
    third_name_paragraph = copy.deepcopy(cover[5])
    set_paragraph_text(third_name_paragraph, "DEVANSHI AGRAWAL [RA2311003010075]")
    cover.insert(6, third_name_paragraph)

    for name_index in (4, 5, 6):
        set_font_size(cover[name_index], "24")
        normalize_centered_name_paragraph(cover[name_index])

    replace_first_matching_paragraph(cover, "DR. ASWATHY K CHERIAN", "DR. PAUL T SHEEBA")
    replace_first_matching_paragraph(
        cover,
        "Assistant Professor, Department of Computing Technologies",
        "Associate Professor, Department of Data Science & Business Systems",
    )
    replace_first_matching_paragraph(
        cover,
        "DEPARTMENT OF COMPUTATIONAL INTELLIGENCE COLLEGE OF ENGINEERING AND TECHNOLOGY",
        "DEPARTMENT OF DATA SCIENCE & BUSINESS SYSTEMS COLLEGE OF ENGINEERING AND TECHNOLOGY",
    )
    replace_first_matching_paragraph(
        cover,
        "OCTOBER 2025",
        "APRIL 2026",
    )
    return cover


def keep_from_bonafide(generated_body_children: list[ET.Element]) -> list[ET.Element]:
    kept: list[ET.Element] | None = None
    for index, element in enumerate(generated_body_children):
        if paragraph_text(element) == "BONAFIDE CERTIFICATE":
            kept = [copy.deepcopy(child) for child in generated_body_children[index:]]
            break
    if kept is None:
        raise ValueError("Could not find BONAFIDE CERTIFICATE in generated report.")

    rebuilt: list[ET.Element] = []
    for element in kept:
        if paragraph_text(element) in {
            "ACKNOWLEDGEMENTS",
            "ABSTRACT",
            "TABLE OF CONTENTS",
            "LIST OF FIGURES",
            "LIST OF TABLES",
            "ABBREVIATIONS",
            "1. INTRODUCTION",
        }:
            rebuilt.append(make_page_break_paragraph())
            ensure_page_break_before(element)
        rebuilt.append(element)
    return rebuilt


def patch_footer(xml_text: str) -> str:
    return (
        xml_text.replace("PAGE 10 | NEUROFUSION – PD", "UNAUTHORIZED DRONE DETECTION")
        .replace("PAGE 10 | NEUROFUSION-PD", "UNAUTHORIZED DRONE DETECTION")
        .replace("PAGE 10 | UNAUTHORIZED DRONE DETECTION", "UNAUTHORIZED DRONE DETECTION")
        .replace("NEUROFUSION – PD", "UNAUTHORIZED DRONE DETECTION")
        .replace("NEUROFUSION-PD", "UNAUTHORIZED DRONE DETECTION")
    )


def rebuild_docx(temp_docx: Path, output_docx: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        work_dir = tmp_root / "work"
        sample_dir = tmp_root / "sample"
        with zipfile.ZipFile(temp_docx) as zf:
            zf.extractall(work_dir)
        with zipfile.ZipFile(REFERENCE_DOCX) as zf:
            zf.extractall(sample_dir)

        sample_document = ET.parse(sample_dir / "word/document.xml")
        sample_body = sample_document.getroot().find("w:body", NS)
        if sample_body is None:
            raise ValueError("Sample document body not found.")

        generated_document = ET.parse(work_dir / "word/document.xml")
        generated_body = generated_document.getroot().find("w:body", NS)
        if generated_body is None:
            raise ValueError("Generated document body not found.")

        cover_elements = build_cover(list(sample_body))
        report_elements = keep_from_bonafide(list(generated_body))

        generated_body.clear()
        for element in cover_elements + report_elements:
            generated_body.append(element)

        generated_document.write(work_dir / "word/document.xml", encoding="utf-8", xml_declaration=True)

        footer_path = work_dir / "word/footer1.xml"
        if footer_path.exists():
            footer_path.write_text(patch_footer(footer_path.read_text(encoding="utf-8")), encoding="utf-8")

        with zipfile.ZipFile(output_docx, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(work_dir.rglob("*")):
                if path.is_file():
                    zf.write(path, path.relative_to(work_dir))


def main() -> None:
    if not SOURCE_MD.exists():
        raise FileNotFoundError(SOURCE_MD)
    if not REFERENCE_DOCX.exists():
        raise FileNotFoundError(REFERENCE_DOCX)

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_docx = Path(tmp_dir) / "base.docx"
        run_pandoc(temp_docx)
        rebuild_docx(temp_docx, OUTPUT_DOCX)

    # Keep a plain backup alongside the template-matched file if needed later.
    plain_docx = WORKSPACE / "UNAUTHORIZED_DRONE_DETECTION_FINAL_REPORT.docx"
    if plain_docx.exists():
        backup = WORKSPACE / "UNAUTHORIZED_DRONE_DETECTION_FINAL_REPORT_plain_backup.docx"
        shutil.copy2(plain_docx, backup)

    print(OUTPUT_DOCX)


if __name__ == "__main__":
    main()
