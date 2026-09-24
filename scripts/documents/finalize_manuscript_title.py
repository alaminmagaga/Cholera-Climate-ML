from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import xml.etree.ElementTree as ET


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML_NS = "http://www.w3.org/XML/1998/namespace"
NS = {"w": W_NS}
ET.register_namespace("w", W_NS)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "docs" / "research_outputs" / "paper_2018_2025" / "cholera_nigeria_ml_paper_v3_revised.docx"
OUT = PROJECT_ROOT / "docs" / "research_outputs" / "paper_2018_2025" / "cholera_nigeria_ml_paper_final.docx"

TITLE_OLD = "Development and Temporal Evaluation of Machine-Learning Models for One-Month-Ahead Reported Cholera Activity in Nigerian States"
TITLE_NEW = "Predicting Monthly Reported Cholera Activity Across Nigerian States Using Machine Learning and Epidemiological, Climate, and Structural Vulnerability Data"

RUNNING_TITLE_OLD = "Running title: Temporal Prediction of Reported Cholera Activity in Nigeria"
RUNNING_TITLE_NEW = "Running title: Monthly Reported Cholera Activity Prediction in Nigeria"


def paragraph_text(paragraph: ET.Element) -> str:
    return "".join(text.text or "" for text in paragraph.findall(".//w:t", NS))


def set_paragraph_text(paragraph: ET.Element, text: str) -> None:
    paragraph_props = paragraph.find("w:pPr", NS)
    for child in list(paragraph):
        if child is not paragraph_props:
            paragraph.remove(child)

    run = ET.Element(f"{{{W_NS}}}r")
    text_node = ET.SubElement(run, f"{{{W_NS}}}t")
    if text.startswith(" ") or text.endswith(" ") or "  " in text:
        text_node.set(f"{{{XML_NS}}}space", "preserve")
    text_node.text = text
    paragraph.append(run)


def main() -> None:
    with ZipFile(SRC, "r") as source_zip:
        root = ET.fromstring(source_zip.read("word/document.xml"))
        file_bytes = {info.filename: source_zip.read(info.filename) for info in source_zip.infolist()}

    changed = 0
    for paragraph in root.findall(".//w:p", NS):
        text = paragraph_text(paragraph)
        if text == TITLE_OLD:
            set_paragraph_text(paragraph, TITLE_NEW)
            changed += 1
        elif text == RUNNING_TITLE_OLD:
            set_paragraph_text(paragraph, RUNNING_TITLE_NEW)
            changed += 1

    file_bytes["word/document.xml"] = ET.tostring(root, encoding="utf-8", xml_declaration=True)

    with ZipFile(OUT, "w", ZIP_DEFLATED) as output_zip:
        for name, data in file_bytes.items():
            output_zip.writestr(name, data)

    print(f"Created {OUT}")
    print(f"Changed paragraphs: {changed}")


if __name__ == "__main__":
    main()
