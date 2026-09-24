from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import itertools
import re
import xml.etree.ElementTree as ET


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"

NS = {
    "w": W_NS,
    "r": R_NS,
    "wp": WP_NS,
    "a": A_NS,
    "pic": PIC_NS,
    "rel": REL_NS,
    "ct": CT_NS,
}

ET.register_namespace("w", W_NS)
ET.register_namespace("r", R_NS)
ET.register_namespace("wp", WP_NS)
ET.register_namespace("a", A_NS)
ET.register_namespace("pic", PIC_NS)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCX_PATH = PROJECT_ROOT / "docs" / "research_outputs" / "paper_2018_2025" / "cholera_nigeria_ml_paper_v2_checked.docx"
OUTPUT_PATH = PROJECT_ROOT / "docs" / "research_outputs" / "paper_2018_2025" / "cholera_nigeria_ml_paper_v2_final.docx"
FIGURE_DIR = PROJECT_ROOT / "visualizations" / "paper_2018_2025"
MAX_WIDTH_INCHES = 6.0
EMU_PER_INCH = 914400


def read_png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG file")
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    return width, height


def paragraph_text(paragraph: ET.Element) -> str:
    return "".join(node.text or "" for node in paragraph.findall(".//w:t", NS))


def next_rid(rels_root: ET.Element) -> str:
    ids = []
    for rel in rels_root.findall("rel:Relationship", NS):
        rid = rel.attrib.get("Id", "")
        if rid.startswith("rId"):
            try:
                ids.append(int(rid[3:]))
            except ValueError:
                continue
    return f"rId{max(ids, default=0) + 1}"


def ensure_png_content_type(content_types_root: ET.Element) -> None:
    for default in content_types_root.findall("ct:Default", NS):
        if default.attrib.get("Extension") == "png":
            return
    ET.SubElement(
        content_types_root,
        f"{{{CT_NS}}}Default",
        {"Extension": "png", "ContentType": "image/png"},
    )


def build_drawing(rid: str, image_name: str, cx: int, cy: int, docpr_id: int) -> ET.Element:
    xml = f"""
    <w:drawing xmlns:w="{W_NS}" xmlns:r="{R_NS}" xmlns:wp="{WP_NS}" xmlns:a="{A_NS}" xmlns:pic="{PIC_NS}">
      <wp:inline distT="0" distB="0" distL="0" distR="0">
        <wp:extent cx="{cx}" cy="{cy}"/>
        <wp:effectExtent l="0" t="0" r="0" b="0"/>
        <wp:docPr id="{docpr_id}" name="{image_name}" descr="{image_name}"/>
        <wp:cNvGraphicFramePr>
          <a:graphicFrameLocks noChangeAspect="1"/>
        </wp:cNvGraphicFramePr>
        <a:graphic>
          <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
            <pic:pic>
              <pic:nvPicPr>
                <pic:cNvPr id="0" name="{image_name}"/>
                <pic:cNvPicPr/>
              </pic:nvPicPr>
              <pic:blipFill>
                <a:blip r:embed="{rid}"/>
                <a:stretch>
                  <a:fillRect/>
                </a:stretch>
              </pic:blipFill>
              <pic:spPr>
                <a:xfrm>
                  <a:off x="0" y="0"/>
                  <a:ext cx="{cx}" cy="{cy}"/>
                </a:xfrm>
                <a:prstGeom prst="rect">
                  <a:avLst/>
                </a:prstGeom>
              </pic:spPr>
            </pic:pic>
          </a:graphicData>
        </a:graphic>
      </wp:inline>
    </w:drawing>
    """
    return ET.fromstring(xml)


def replace_cell_with_image(cell: ET.Element, drawing: ET.Element) -> None:
    tc_pr = cell.find("w:tcPr", NS)
    for child in list(cell):
        if child is not tc_pr:
            cell.remove(child)

    paragraph = ET.Element(f"{{{W_NS}}}p")
    ppr = ET.SubElement(paragraph, f"{{{W_NS}}}pPr")
    ET.SubElement(ppr, f"{{{W_NS}}}jc", {f"{{{W_NS}}}val": "center"})
    run = ET.SubElement(paragraph, f"{{{W_NS}}}r")
    run.append(drawing)
    cell.append(paragraph)


def main() -> None:
    with ZipFile(DOCX_PATH, "r") as zin:
        doc_root = ET.fromstring(zin.read("word/document.xml"))
        rels_root = ET.fromstring(zin.read("word/_rels/document.xml.rels"))
        content_types_root = ET.fromstring(zin.read("[Content_Types].xml"))
        file_bytes = {info.filename: zin.read(info.filename) for info in zin.infolist()}

    ensure_png_content_type(content_types_root)

    existing_media = {
        name for name in file_bytes.keys() if name.startswith("word/media/")
    }

    docpr_counter = itertools.count(1000)
    inserted = 0

    for table in doc_root.findall(".//w:tbl", NS):
        cell_text = "".join(paragraph_text(p) for p in table.findall(".//w:p", NS))
        if "[ INSERT FIGURE" not in cell_text or "Suggested file:" not in cell_text:
            continue

        match = re.search(r"Suggested file:\s*([A-Za-z0-9_.-]+)", cell_text)
        if not match:
            continue

        figure_name = match.group(1).strip()
        figure_path = FIGURE_DIR / figure_name
        if not figure_path.exists():
            raise FileNotFoundError(f"Missing figure file: {figure_path}")

        width_px, height_px = read_png_size(figure_path)
        max_width_emu = int(MAX_WIDTH_INCHES * EMU_PER_INCH)
        width_emu = min(max_width_emu, int(width_px / 96 * EMU_PER_INCH))
        aspect = height_px / width_px
        height_emu = int(width_emu * aspect)

        media_name = f"word/media/{figure_name}"
        if media_name in existing_media:
            stem = Path(figure_name).stem
            suffix = Path(figure_name).suffix
            idx = 2
            while media_name in existing_media:
                media_name = f"word/media/{stem}_{idx}{suffix}"
                idx += 1
        existing_media.add(media_name)
        file_bytes[media_name] = figure_path.read_bytes()

        rid = next_rid(rels_root)
        ET.SubElement(
            rels_root,
            f"{{{REL_NS}}}Relationship",
            {
                "Id": rid,
                "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
                "Target": media_name.replace("word/", ""),
            },
        )

        drawing = build_drawing(
            rid=rid,
            image_name=figure_name,
            cx=width_emu,
            cy=height_emu,
            docpr_id=next(docpr_counter),
        )

        first_cell = table.find(".//w:tc", NS)
        if first_cell is None:
            continue
        replace_cell_with_image(first_cell, drawing)
        inserted += 1

    file_bytes["word/document.xml"] = ET.tostring(doc_root, encoding="utf-8", xml_declaration=True)
    file_bytes["word/_rels/document.xml.rels"] = ET.tostring(rels_root, encoding="utf-8", xml_declaration=True)
    file_bytes["[Content_Types].xml"] = ET.tostring(content_types_root, encoding="utf-8", xml_declaration=True)

    with ZipFile(OUTPUT_PATH, "w", ZIP_DEFLATED) as zout:
        for name, data in file_bytes.items():
            zout.writestr(name, data)

    print(f"Inserted {inserted} figures into {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
