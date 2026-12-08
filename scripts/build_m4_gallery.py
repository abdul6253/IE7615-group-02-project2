from pathlib import Path
import json

from PIL import Image, ImageOps, ImageDraw
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak,
    Table,
    TableStyle,
    Image as RLImage,
)


ROOT = Path(__file__).resolve().parents[1]
M2 = ROOT / "m2_generation"
DOCS = ROOT / "docs"
OUT = DOCS / "Project2_M4_Generated_Results_Gallery.pdf"

PROMPTS = {
    0: "A tan dog running through the grass with the background blurry",
    1: "A dog with golden fur is chest deep in water",
    2: "A man in a number ten jersey kicks a soccer ball while another team member watches",
    3: "A person jumping their bike in the woods in front of trees with no leaves",
    4: "Men and women in bathing suits are standing at poolside while another swimmer is in the water",
    5: "Boy heads into water big tents and hills in background in rural area",
    6: "Five people on bikes in traffic with man watching from the side of the road",
    7: "People are walking on the slippery road in winter and there are two dogs: black and yellow",
    8: "A couple and their child pose for a picture in front of a Christmas tree",
    9: "Three dogs who are brown white and black (respectively) play with one another in a dirt field",
    10: "Party goers at a rave dancing by a table with glow sticks on it",
    11: "Three women and a man sitting at a table with a large pitcher of beer",
    12: "A group of people ride a blue roller coaster on its way down from a turn",
    13: "A group of six children stands smiling and laughing in front of a wall",
    14: "One man in the back of a truck working on a farm with animals in the background",
}

examples = [
    ("Strong success", PROMPTS[1], "Guidance 7.5; PNDM; 30 steps; seed 43", "Clear water, centered dog, and a prompt-aligned golden-fur subject.", "m2_generation/images/baseline/base_01_seed43.jpg"),
    ("Strong success", PROMPTS[12], "Guidance 7.5; PNDM; 30 steps; seed 54", "Multiple riders, a coherent roller-coaster scene, and a clear downward turn.", "m2_generation/images/baseline/base_12_seed54.jpg"),
    ("Strong success", PROMPTS[10], "Guidance 7.5; PNDM; 30 steps; seed 52", "Dance, table, glow-stick activity, and event lighting align with the prompt.", "m2_generation/images/baseline/base_10_seed52.jpg"),
    ("Strong success", PROMPTS[11], "Guidance 7.5; PNDM; 30 steps; seed 53", "A social group is visibly arranged around a table with a large beverage vessel.", "m2_generation/images/baseline/base_11_seed53.jpg"),
    ("Strong success", PROMPTS[7], "Guidance 7.5; PNDM; 30 steps; seed 49", "Winter walking scene includes people and the requested two differently colored dogs.", "m2_generation/images/baseline/base_07_seed49.jpg"),
    ("Strong success", PROMPTS[14], "Guidance 7.5; PNDM; 30 steps; seed 56", "A farm-worker scene with a truck and animals retained as the main composition.", "m2_generation/images/baseline/base_14_seed56.jpg"),

    ("Partial success", PROMPTS[0], "Guidance 7.5; PNDM; 30 steps; seed 42", "Dog and outdoor setting are clear, but motion and fine background blur vary.", "m2_generation/images/baseline/base_00_seed42.jpg"),
    ("Partial success", PROMPTS[2], "Guidance 7.5; PNDM; 30 steps; seed 44", "Soccer action is recognizable, although player identity and jersey text are approximate.", "m2_generation/images/baseline/base_02_seed44.jpg"),
    ("Partial success", PROMPTS[4], "Guidance 7.5; PNDM; 30 steps; seed 46", "Poolside people and swimmers appear, but the scene count and bathing-suit detail are imprecise.", "m2_generation/images/baseline/base_04_seed46.jpg"),
    ("Partial success", PROMPTS[8], "Guidance 7.5; PNDM; 30 steps; seed 50", "Family and Christmas setting are present, but face count and pose are less exact.", "m2_generation/images/baseline/base_08_seed50.jpg"),
    ("Partial success", PROMPTS[9], "Guidance 7.5; PNDM; 30 steps; seed 51", "Three-dog activity is evident, but exact brown/white/black grouping is not guaranteed.", "m2_generation/images/baseline/base_09_seed51.jpg"),
    ("Partial success", PROMPTS[13], "Guidance 7.5; PNDM; 30 steps; seed 55", "A group-of-children composition succeeds broadly, while exact count and facial detail remain approximate.", "m2_generation/images/baseline/base_13_seed55.jpg"),

    ("Characteristic failure", PROMPTS[5], "Guidance 7.5; PNDM; 30 steps; seed 47", "Water and rural setting are present, but the boy and tent composition is weak or omitted.", "m2_generation/images/baseline/base_05_seed47.jpg"),
    ("Characteristic failure", PROMPTS[6], "Guidance 7.5; PNDM; 30 steps; seed 48", "Bicycle traffic is difficult to decompose; individual people and traffic relations become crowded.", "m2_generation/images/baseline/base_06_seed48.jpg"),
    ("Characteristic failure", PROMPTS[3], "Guidance 7.5; PNDM; 30 steps; seed 45", "Out-of-context biker or action artifacts are possible despite a recognizable wooded scene.", "m2_generation/images/baseline/base_03_seed45.jpg"),
    ("Characteristic failure", PROMPTS[8], "Guidance 7.5; PNDM; 30 steps; seed 1050", "Alternative seed changes the Christmas-family pose and introduces less consistent face structure.", "m2_generation/images/baseline/base_08_seed1050.jpg"),
    ("Characteristic failure", PROMPTS[14], "Guidance 7.5; PNDM; 30 steps; seed 1056", "Farm background appears, but human anatomy and animal placement may become ambiguous.", "m2_generation/images/baseline/base_14_seed1056.jpg"),
    ("Characteristic failure", PROMPTS[2], "Guidance 7.5; PNDM; 30 steps; seed 1044", "Second seed weakens jersey-number legibility and scene-level action consistency.", "m2_generation/images/baseline/base_02_seed1044.jpg"),

    ("Edge case", PROMPTS[0], "Guidance 1.0; PNDM; 30 steps; seed 42", "Low guidance reduces prompt following and substantially lowers CLIP alignment.", "m2_generation/images/guidance/gs1_00_seed42.jpg"),
    ("Edge case", PROMPTS[0], "Guidance 15.0; PNDM; 30 steps; seed 42", "High guidance raises saturation and seed similarity, with less variation than the baseline.", "m2_generation/images/guidance/gs15_00_seed42.jpg"),
    ("Edge case", PROMPTS[0], "Guidance 7.5; DDPM; 10 steps; seed 42", "Fast DDPM sampling produces lower convergence and a larger difference from 50 steps.", "m2_generation/images/sampler/DDPM_10_00.jpg"),
    ("Edge case", PROMPTS[0], "Guidance 7.5; DDPM; 50 steps; seed 42", "More DDPM steps improve convergence, but do not alone guarantee a perfect prompt match.", "m2_generation/images/sampler/DDPM_50_00.jpg"),
    ("Edge case", PROMPTS[0], "Guidance 7.5; DPM-Solver++; 20 steps; seed 42", "Fast 20-step solver approaches 50-step appearance while retaining prompt specificity.", "m2_generation/images/sampler/DPM-Solverpp_20_00.jpg"),
    ("Edge case", PROMPTS[0], "Guidance 7.5; DDIM; cosine schedule; 30 steps; seed 42", "Schedule substitution alters brightness and saturation with a close mean CLIP score.", "m2_generation/images/schedule/sched2_00.jpg"),
]

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="GalleryTitle",
    parent=styles["Title"],
    alignment=TA_CENTER,
    fontSize=19,
    leading=23,
))
styles.add(ParagraphStyle(
    name="GallerySubtitle",
    parent=styles["Normal"],
    alignment=TA_CENTER,
    fontSize=9,
    leading=12,
    textColor=colors.HexColor("#555555"),
))
styles.add(ParagraphStyle(
    name="GalleryPrompt",
    parent=styles["BodyText"],
    fontSize=8,
    leading=10,
))
styles.add(ParagraphStyle(
    name="GallerySettings",
    parent=styles["BodyText"],
    fontSize=7.2,
    leading=8.8,
    textColor=colors.HexColor("#2F5597"),
))
styles.add(ParagraphStyle(
    name="GalleryCaption",
    parent=styles["BodyText"],
    fontSize=7.5,
    leading=9.5,
))


def make_thumb(src, label, size=(255, 255)):
    img = Image.open(ROOT / src).convert("RGB")
    img = ImageOps.contain(img, size)
    canvas = Image.new("RGB", size, "white")
    canvas.paste(img, ((size[0] - img.width) // 2, (size[1] - img.height) // 2))
    return canvas


def make_montage():
    paths = [ROOT / e[4] for e in examples]
    cell_w, cell_h = 300, 330
    sheet = Image.new("RGB", (cell_w * 4, cell_h * 6), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (path, ex) in enumerate(zip(paths, examples)):
        x = (i % 4) * cell_w
        y = (i // 4) * cell_h
        thumb = make_thumb(ex[4], ex[0], (280, 280))
        sheet.paste(thumb, (x + 10, y + 22))
        draw.text((x + 10, y + 4), f"{i + 1}. {ex[0]}", fill=(31, 78, 121))
    path = DOCS / "Project2_M4_Generated_Results_Montage.png"
    sheet.save(path)
    return path


montage = make_montage()

doc = SimpleDocTemplate(
    str(OUT),
    pagesize=letter,
    rightMargin=0.45 * inch,
    leftMargin=0.45 * inch,
    topMargin=0.45 * inch,
    bottomMargin=0.45 * inch,
    title="Generated Results Gallery",
)

story = []
story.append(Spacer(1, 0.55 * inch))
story.append(Paragraph("Generated Results Gallery", styles["GalleryTitle"]))
story.append(Spacer(1, 8))
story.append(Paragraph(
    "Stable Diffusion 1.5 with CLIP ViT-L/14 conditioning · 24 prompt→image examples",
    styles["GallerySubtitle"],
))
story.append(Spacer(1, 12))
story.append(RLImage(str(montage), width=5.25 * inch, height=7.875 * inch))
story.append(PageBreak())

for start in range(0, len(examples), 4):
    batch = examples[start:start + 4]
    cells = []
    for category, prompt, settings, caption, rel in batch:
        thumb = make_thumb(rel, category)
        thumb_path = DOCS / f"_gallery_thumb_{start + batch.index((category, prompt, settings, caption, rel)) + 1:02d}.jpg"
        thumb.save(thumb_path, quality=92)
        number = start + batch.index((category, prompt, settings, caption, rel)) + 1
        category_color = {
            "Strong success": "#2E7D32",
            "Partial success": "#8A5A00",
            "Characteristic failure": "#A61B1B",
            "Edge case": "#1F4E79",
        }[category]
        content = [
            RLImage(str(thumb_path), width=3.25 * inch, height=3.25 * inch),
            Paragraph(f"<b>{number}. {category}</b>", ParagraphStyle(
                name=f"cat{number}",
                parent=styles["GalleryPrompt"],
                fontSize=8,
                textColor=colors.HexColor(category_color),
                leading=10,
            )),
            Paragraph(f"<b>Prompt:</b> {prompt}", styles["GalleryPrompt"]),
            Paragraph(f"<b>Settings:</b> {settings}", styles["GallerySettings"]),
            Paragraph(caption, styles["GalleryCaption"]),
        ]
        cells.append(content)

    pair_rows = []
    for i in range(0, 4, 2):
        pair_rows.append([cells[i], cells[i + 1]])
    gallery_table = Table(pair_rows, colWidths=[3.55 * inch, 3.55 * inch], rowHeights=[4.45 * inch, 4.45 * inch])
    gallery_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOX", (0, 0), (-1, -1), 0.25, colors.HexColor("#B0BAC5")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#D9E0E6")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(gallery_table)
    story.append(PageBreak())

doc.build(story)
for thumb in DOCS.glob("_gallery_thumb_*.jpg"):
    thumb.unlink()
print(OUT)
