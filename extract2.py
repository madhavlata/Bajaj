import os
import re
import json
import tempfile
import requests
from statistics import median
from pdf2image import convert_from_path
import pytesseract
from pytesseract import Output

# === CONFIG ===
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
poppler_path = r"C:\Users\alien\Downloads\Release-24.08.0-0\poppler-24.08.0\Library\bin"

# Output directories
base_dirs = {
    "policy": "data/policy/",
    "section": "data/section/",
    "clause": "data/clause/",
    "sentence": "data/sentence/"
}
for d in base_dirs.values():
    os.makedirs(d, exist_ok=True)


# -----------------------
# Utilities & OCR helpers
# -----------------------
def download_pdf_if_needed(source):
    """If source is a URL, download to temp file and return path and a flag (downloaded)."""
    if str(source).lower().startswith("http"):
        resp = requests.get(source, stream=True, timeout=30)
        resp.raise_for_status()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        with open(tmp.name, "wb") as f:
            f.write(resp.content)
        return tmp.name, True
    else:
        return source, False


def ocr_pages_and_lines(pdf_path):
    """
    Convert PDF -> images -> run image_to_data to get per-line text + geometry.
    Returns:
      - pages_text: dict page_i -> full page text
      - lines: list of line dicts: {'page': int, 'line_num': int, 'text': str, 'avg_height': float, 'top': int}
    """
    images = convert_from_path(pdf_path, poppler_path=poppler_path)
    pages_text = {}
    lines = []

    for page_idx, image in enumerate(images, start=1):
        data = pytesseract.image_to_data(image, output_type=Output.DICT)
        # group words by (page_idx, line_num) -> assemble lines
        line_map = {}
        n = len(data['text'])
        for i in range(n):
            text = data['text'][i].strip()
            if text == "":
                continue
            line_key = data['line_num'][i]
            if line_key not in line_map:
                line_map[line_key] = {
                    'words': [],
                    'heights': [],
                    'tops': [],
                    'lefts': []
                }
            line_map[line_key]['words'].append(text)
            line_map[line_key]['heights'].append(int(data['height'][i]) if data['height'][i] else 0)
            line_map[line_key]['tops'].append(int(data['top'][i]) if data['top'][i] else 0)
            line_map[line_key]['lefts'].append(int(data['left'][i]) if data['left'][i] else 0)

        # Convert line_map to ordered lines
        ordered_line_nums = sorted(line_map.keys())
        page_lines_text = []
        for ln in ordered_line_nums:
            words = line_map[ln]['words']
            avg_h = (sum(line_map[ln]['heights']) / len(line_map[ln]['heights'])) if line_map[ln]['heights'] else 0
            top = min(line_map[ln]['tops']) if line_map[ln]['tops'] else 0
            text = " ".join(words).strip()
            page_lines_text.append(text)
            lines.append({
                'page': page_idx,
                'line_num': ln,
                'text': text,
                'avg_height': avg_h,
                'top': top
            })
        pages_text[f"page_{page_idx}"] = "\n".join(page_lines_text).strip()

    return pages_text, lines


# -----------------------
# Heuristic detection
# -----------------------
NUM_HEADING_REGEX = re.compile(r'^\s*(?:\d+|[IVXLCDM]+|[A-Za-z])(?:[.)]|\.)?(?:\s+\d+)*\b')  # 1.  I.  A)  1.1
CLAUSE_REGEX = re.compile(r'(?m)^\s*(\d+(?:\.\d+)*)[.)\s]+\s*(.+)')  # lines starting with 1. or 1.1


def detect_heading_lines(lines):
    """Return indices (into lines) that are considered headings using mixed heuristics."""
    heights = [l['avg_height'] for l in lines if l['avg_height'] > 0]
    med_h = median(heights) if heights else 0
    heading_indices = []

    for idx, l in enumerate(lines):
        text = l['text'].strip()
        if not text:
            continue
        # heuristics
        is_short = len(text) <= 120 and len(text.split()) <= 8
        is_all_caps = text.isupper() and any(ch.isalpha() for ch in text)
        is_numbered = bool(NUM_HEADING_REGEX.match(text))
        is_large_font = (med_h > 0) and (l['avg_height'] >= med_h * 1.2)

        # More relaxed rule for short lines (title-like)
        title_like = is_short and (is_all_caps or is_numbered or is_large_font)

        if title_like:
            heading_indices.append(idx)

    # Filter out headings that are too close together (dedupe by page and top)
    filtered = []
    last_top_by_page = {}
    for idx in heading_indices:
        l = lines[idx]
        page = l['page']
        top = l['top']
        # if previous heading in same page is within 10 px, skip
        if page in last_top_by_page and abs(top - last_top_by_page[page]) < 10:
            continue
        filtered.append(idx)
        last_top_by_page[page] = top

    return filtered


# -----------------------
# Structure extraction
# -----------------------
def split_sentences(text):
    sentence_endings = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9])')
    sentences = sentence_endings.split(text)
    return [s.strip() for s in sentences if s.strip()]


def text_from_lines(lines, start_idx, end_idx):
    """Concatenate lines[start_idx:end_idx] into one text block."""
    return "\n".join([l['text'] for l in lines[start_idx:end_idx]]).strip()


def extract_structure_from_text_and_lines(pages_text, lines):
    structured_output = {"document_title": "Document", "sections": []}
    all_sections = []
    all_clauses = []
    all_sentences = []

    heading_idxs = detect_heading_lines(lines)

    if not heading_idxs:
        # fallback: try paragraph splitting across full text (by double newlines)
        full_text = "\n\n".join(pages_text.values())
        paragraphs = [p.strip() for p in re.split(r'\n{2,}', full_text) if p.strip()]
        # create one section per paragraph, and inside sections try to find clauses
        for s_idx, para in enumerate(paragraphs, start=1):
            section_title = para.split("\n", 1)[0][:100]  # first line as title (trim)
            section_body = para
            clauses = extract_clauses_from_body(section_body)
            section_data = {"section_id": s_idx, "section_title": section_title, "clauses": clauses}
            structured_output["sections"].append(section_data)
            all_sections.append(section_data)
            for c in clauses:
                all_clauses.append(c)
                for si, sent in enumerate(c['sentences'], start=1):
                    all_sentences.append({
                        "section_id": s_idx,
                        "clause_id": c['clause_id'],
                        "sentence_id": si,
                        "sentence_text": sent
                    })
        return structured_output, all_sections, all_clauses, all_sentences

    # If we have heading indices, split document using those
    heading_idxs_sorted = sorted(heading_idxs)
    # Add sentinel end
    heading_idxs_sorted.append(len(lines))

    for sec_num, start_idx in enumerate(heading_idxs_sorted[:-1], start=1):
        end_idx = heading_idxs_sorted[sec_num]  # next heading index
        title_line = lines[start_idx]['text'].strip()
        body_text = text_from_lines(lines, start_idx + 1, end_idx)
        if not body_text:
            # if no body (heading only), attempt to merge following few lines
            body_text = text_from_lines(lines, start_idx + 1, min(end_idx, start_idx + 6))

        clauses = extract_clauses_from_body(body_text)
        section_data = {
            "section_id": sec_num,
            "section_title": title_line if title_line else f"Section {sec_num}",
            "clauses": clauses
        }
        structured_output["sections"].append(section_data)
        all_sections.append(section_data)

        for c in clauses:
            all_clauses.append(c)
            for si, sent in enumerate(c['sentences'], start=1):
                all_sentences.append({
                    "section_id": sec_num,
                    "clause_id": c['clause_id'],
                    "sentence_id": si,
                    "sentence_text": sent
                })

    return structured_output, all_sections, all_clauses, all_sentences


def extract_clauses_from_body(body_text):
    """Try to find numbered clauses; otherwise split body into paragraphs as clauses."""
    clauses = []
    if not body_text or not body_text.strip():
        return clauses

    # Look for numbered clauses as separate lines
    matches = list(CLAUSE_REGEX.finditer(body_text))
    if matches and len(matches) >= 1:
        # We'll partition text by match starts
        starts = [m.start() for m in matches] + [len(body_text)]
        for idx, m in enumerate(matches, start=1):
            clause_id = idx
            title = m.group(2)[:120].strip()  # approximate title from matched group
            start_pos = m.start()
            end_pos = starts[idx] if idx < len(starts) else len(body_text)
            clause_text = body_text[start_pos:end_pos].strip()
            # remove leading numbering label from clause_text
            clause_text = re.sub(r'^\s*\d+(?:\.\d+)*[.)\s]+', '', clause_text).strip()
            sentences = split_sentences(clause_text)
            clause_data = {
                "section_id": None,
                "clause_id": clause_id,
                "clause_title": title if title else f"Clause {clause_id}",
                "clause_text": clause_text,
                "sentences": sentences
            }
            clauses.append(clause_data)
        return clauses

    # fallback: split into paragraphs by double newlines or by single newline followed by indent
    paras = [p.strip() for p in re.split(r'\n{2,}', body_text) if p.strip()]
    if not paras:
        paras = [p.strip() for p in body_text.splitlines() if p.strip()]

    for idx, p in enumerate(paras, start=1):
        sentences = split_sentences(p)
        clause_data = {
            "section_id": None,
            "clause_id": idx,
            "clause_title": p.split("\n", 1)[0][:120],
            "clause_text": p,
            "sentences": sentences
        }
        clauses.append(clause_data)

    return clauses


# -----------------------
# Main process function
# -----------------------
def process_pdf_source(source, out_basename="policy"):
    """
    source: local file path or http(s) url
    Saves four JSON files under data/* folders (policy, section, clause, sentence).
    """
    pdf_path, downloaded = download_pdf_if_needed(source)
    try:
        print(f"Processing PDF: {pdf_path}")
        pages_text, lines = ocr_pages_and_lines(pdf_path)
        structured_policy, sections_list, clauses_list, sentences_list = extract_structure_from_text_and_lines(pages_text, lines)

        # Save policy-level
        with open(os.path.join(base_dirs["policy"], f"policy.json"), "w", encoding="utf-8") as pf:
            json.dump(structured_policy, pf, indent=2, ensure_ascii=False)

        # Save section-level
        with open(os.path.join(base_dirs["section"], f"sections.json"), "w", encoding="utf-8") as sf:
            json.dump(sections_list, sf, indent=2, ensure_ascii=False)

        # Save clause-level
        with open(os.path.join(base_dirs["clause"], f"clauses.json"), "w", encoding="utf-8") as cf:
            json.dump(clauses_list, cf, indent=2, ensure_ascii=False)

        # Save sentence-level
        with open(os.path.join(base_dirs["sentence"], f"sentences.json"), "w", encoding="utf-8") as stf:
            json.dump(sentences_list, stf, indent=2, ensure_ascii=False)

        print("✅ Extraction complete")
        print(f"Policy file: {base_dirs['policy']}policy.json")
        print(f"Sections file: {base_dirs['section']}sections.json")
        print(f"Clauses file: {base_dirs['clause']}clauses.json")
        print(f"Sentences file: {base_dirs['sentence']}sentences.json")

    finally:
        if downloaded:
            try:
                os.remove(pdf_path)
            except Exception:
                pass


# -----------------------
# Example usage:
# -----------------------
if __name__ == "__main__":
    # either a local file path:
    # process_pdf_source("BAJHLIP23020V012223.pdf", out_basename="BAJH_local")
    # or a URL:
    # process_pdf_source("https://example.com/policy.pdf", out_basename="BAJH_online")

    # put your PDF path or URL here
    source_input = "BAJHLIP23020V012223.pdf"
    process_pdf_source(source_input, out_basename="policy")
