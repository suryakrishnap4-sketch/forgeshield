import csv
import json
import os
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class VendorTemplate:
    vendor_id: str
    shop_name: str
    tagline: str
    address: str
    gstin: str
    currency: str
    font_path: str
    paper_rgb: Tuple[int, int, int]
    accent_rgb: Tuple[int, int, int]
    layout_style: str
    catalog: List[Tuple[str, float, float]]


def _resolve_font(preferred: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fallbacks = [
        preferred,
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\cour.ttf",
        r"C:\Windows\Fonts\lucon.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for fp in fallbacks:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


VENDOR_TEMPLATES: List[VendorTemplate] = [
    VendorTemplate(
        vendor_id="shop_01",
        shop_name="BLUEBIRD ROASTERS",
        tagline="Artisan Coffee & Bakery",
        address="14 MG Road, Bengaluru 560001",
        gstin="29AABCB4129M1Z5",
        currency="INR",
        font_path=r"C:\Windows\Fonts\consola.ttf",
        paper_rgb=(250, 248, 242),
        accent_rgb=(25, 45, 85),
        layout_style="classic",
        catalog=[
            ("Filter Coffee", 80.0, 120.0),
            ("Cappuccino", 150.0, 210.0),
            ("Butter Croissant", 110.0, 160.0),
            ("Paneer Focaccia", 190.0, 260.0),
            ("Almond Biscotti", 90.0, 140.0),
        ],
    ),
]


def render_synthetic_receipt(
    template: VendorTemplate,
    seed: int = 42,
) -> Tuple[np.ndarray, dict]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    width = 420
    num_items = rng.randint(2, 5)
    chosen_items = rng.sample(template.catalog, k=min(num_items, len(template.catalog)))

    line_items = []
    subtotal = 0.0
    for item_name, p_min, p_max in chosen_items:
        qty = rng.randint(1, 3)
        unit_price = round(rng.uniform(p_min, p_max), 2)
        amount = round(qty * unit_price, 2)
        subtotal += amount
        line_items.append({"name": item_name, "qty": qty, "unit_price": unit_price, "amount": amount})

    tax_rate = rng.choice([0.05, 0.12, 0.18])
    tax_amount = round(subtotal * tax_rate, 2)
    grand_total = round(subtotal + tax_amount, 2)

    rec_date = date(2026, 1, 1) + timedelta(days=rng.randint(0, 330))
    date_str = rec_date.strftime(rng.choice(["%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"]))
    invoice_no = f"INV-{rng.randint(10000, 99999)}"

    height = 360 + len(line_items) * 28
    img = Image.new("RGB", (width, height), color=template.paper_rgb)
    draw = ImageDraw.Draw(img)

    font_title = _resolve_font(template.font_path, 22)
    font_sub = _resolve_font(template.font_path, 13)
    font_body = _resolve_font(template.font_path, 15)
    font_bold = _resolve_font(template.font_path, 17)

    ink = (28, 28, 30)
    y = 22

    if template.layout_style == "modern_box":
        draw.rectangle([20, y, width - 20, y + 54], fill=template.accent_rgb)
        draw.text((34, y + 14), template.shop_name, fill=(255, 255, 255), font=font_title)
        y += 64
    elif template.layout_style == "compact_pos":
        draw.ellipse([24, y, 56, y + 32], fill=template.accent_rgb)
        draw.text((35, y + 7), template.shop_name[0], fill=(255, 255, 255), font=font_bold)
        draw.text((66, y + 4), template.shop_name, fill=template.accent_rgb, font=font_title)
        y += 42
    else:
        draw.rectangle([24, y, width - 24, y + 4], fill=template.accent_rgb)
        y += 12
        draw.text((28, y), template.shop_name, fill=template.accent_rgb, font=font_title)
        y += 30

    draw.text((28, y), template.tagline, fill=(80, 80, 85), font=font_sub)
    y += 20
    draw.text((28, y), template.address, fill=ink, font=font_sub)
    y += 18
    draw.text((28, y), f"GSTIN: {template.gstin}", fill=ink, font=font_sub)
    y += 24

    draw.line([24, y, width - 24, y], fill=(140, 140, 140), width=1)
    y += 10
    draw.text((28, y), f"Bill: {invoice_no}", fill=ink, font=font_body)
    draw.text((width - 175, y), f"Date: {date_str}", fill=ink, font=font_body)
    y += 24
    draw.line([24, y, width - 24, y], fill=(140, 140, 140), width=1)
    y += 12

    for item in line_items:
        label = f"{item['qty']}x {item['name'][:20]}"
        amt_str = f"{item['amount']:.2f}"
        draw.text((28, y), label, fill=ink, font=font_body)
        draw.text((width - 110, y), amt_str, fill=ink, font=font_body)
        y += 26

    y += 6
    draw.line([24, y, width - 24, y], fill=(140, 140, 140), width=1)
    y += 12
    draw.text((28, y), "Subtotal", fill=ink, font=font_body)
    draw.text((width - 110, y), f"{subtotal:.2f}", fill=ink, font=font_body)
    y += 24
    draw.text((28, y), f"GST ({int(tax_rate * 100)}%)", fill=ink, font=font_body)
    draw.text((width - 110, y), f"{tax_amount:.2f}", fill=ink, font=font_body)
    y += 28

    draw.rectangle([24, y - 4, width - 24, y + 26], outline=template.accent_rgb, width=1)
    draw.text((32, y), f"TOTAL ({template.currency})", fill=template.accent_rgb, font=font_bold)
    draw.text((width - 118, y), f"{grand_total:.2f}", fill=template.accent_rgb, font=font_bold)
    y += 38

    draw.text((95, y), "THANK YOU FOR YOUR VISIT!", fill=(90, 90, 95), font=font_sub)

    rgb = np.array(img, dtype=np.float32)
    paper_grain = np_rng.normal(0, 2.2, size=rgb.shape)
    rgb = np.clip(rgb + paper_grain, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    gt = {
        "vendor_id": template.vendor_id,
        "vendor": template.shop_name,
        "date": date_str,
        "total": f"{grand_total:.2f}",
        "invoice_no": invoice_no,
        "items": line_items,
    }
    return bgr, gt


if __name__ == "__main__":
    out_dir = Path("data/vendor_receipts")
    out_dir.mkdir(parents=True, exist_ok=True)
    img_bgr, meta = render_synthetic_receipt(VENDOR_TEMPLATES[0], seed=101)
    cv2.imwrite(str(out_dir / "sample_shop01.png"), img_bgr)
    print("Rendered synthetic receipt:", json.dumps(meta, indent=2))