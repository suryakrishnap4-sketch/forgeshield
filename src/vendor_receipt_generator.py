import csv
import os
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.tamper_generator import apply_degradation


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
        catalog=[("Filter Coffee", 80.0, 120.0), ("Cappuccino", 150.0, 210.0), ("Butter Croissant", 110.0, 160.0), ("Paneer Focaccia", 190.0, 260.0)],
    ),
    VendorTemplate(
        vendor_id="shop_02",
        shop_name="GREENLEAF SUPERMART",
        tagline="Fresh Groceries Daily",
        address="42 Benz Circle, Vijayawada 520010",
        gstin="37AAACG8821K1Z2",
        currency="INR",
        font_path=r"C:\Windows\Fonts\cour.ttf",
        paper_rgb=(245, 250, 245),
        accent_rgb=(22, 105, 55),
        layout_style="modern_box",
        catalog=[("Basmati Rice 1kg", 115.0, 165.0), ("Toor Dal 1kg", 140.0, 195.0), ("Sunflower Oil 1L", 130.0, 175.0), ("Organic Milk 1L", 62.0, 78.0)],
    ),
    VendorTemplate(
        vendor_id="shop_03",
        shop_name="MEDPLUS CARE PHARMACY",
        tagline="24x7 Health & Wellness",
        address="8-2-293 Banjara Hills, Hyderabad",
        gstin="36AABCM9034P1Z9",
        currency="INR",
        font_path=r"C:\Windows\Fonts\arial.ttf",
        paper_rgb=(246, 249, 253),
        accent_rgb=(15, 95, 165),
        layout_style="compact_pos",
        catalog=[("Paracetamol 650mg", 32.0, 48.0), ("Vitamin D3 Caps", 180.0, 260.0), ("Digital Thermometer", 220.0, 340.0), ("Electrolyte Sachet", 25.0, 42.0)],
    ),
    VendorTemplate(
        vendor_id="shop_04",
        shop_name="VOLTIX ELECTRONICS",
        tagline="Smart Gadgets & Cables",
        address="109 Anna Salai, Chennai 600002",
        gstin="33AAACV5512R1Z1",
        currency="INR",
        font_path=r"C:\Windows\Fonts\lucon.ttf",
        paper_rgb=(248, 248, 250),
        accent_rgb=(50, 50, 60),
        layout_style="modern_box",
        catalog=[("USB-C Fast Cable", 299.0, 499.0), ("Wireless Mouse", 650.0, 990.0), ("65W GaN Charger", 1450.0, 2100.0), ("Surge Protector", 550.0, 820.0)],
    ),
    VendorTemplate(
        vendor_id="shop_05",
        shop_name="HIGHWAY STAR FUEL",
        tagline="Automated Fuel Station",
        address="NH-16 Bypass, Guntur 522004",
        gstin="37AABCH3390D1Z8",
        currency="INR",
        font_path=r"C:\Windows\Fonts\consola.ttf",
        paper_rgb=(253, 251, 244),
        accent_rgb=(180, 65, 20),
        layout_style="classic",
        catalog=[("Unleaded Petrol 5L", 510.0, 545.0), ("Turbo Diesel 10L", 920.0, 980.0), ("Engine Oil 1L", 420.0, 560.0), ("Coolant Topup", 180.0, 250.0)],
    ),
    VendorTemplate(
        vendor_id="shop_06",
        shop_name="UDUPI TIFFIN HOUSE",
        tagline="Authentic South Indian Meals",
        address="19 Eluru Road, Vijayawada 520002",
        gstin="37AABCU7710L1Z4",
        currency="INR",
        font_path=r"C:\Windows\Fonts\cour.ttf",
        paper_rgb=(252, 249, 240),
        accent_rgb=(145, 45, 30),
        layout_style="compact_pos",
        catalog=[("Masala Dosa", 75.0, 110.0), ("Ghee Pongal", 70.0, 95.0), ("Idli Vada Combo", 60.0, 85.0), ("South Meals Thali", 130.0, 180.0)],
    ),
    VendorTemplate(
        vendor_id="shop_07",
        shop_name="PAGETURNER BOOKS",
        tagline="Books, Journals & Stationery",
        address="77 Church Street, Bengaluru",
        gstin="29AABCP6102N1Z7",
        currency="INR",
        font_path=r"C:\Windows\Fonts\arial.ttf",
        paper_rgb=(249, 247, 243),
        accent_rgb=(90, 55, 115),
        layout_style="classic",
        catalog=[("Hardcover Notebook", 180.0, 290.0), ("Fountain Pen Ink", 240.0, 380.0), ("Sci-Fi Paperback", 350.0, 520.0), ("Archival Sticky Notes", 95.0, 145.0)],
    ),
    VendorTemplate(
        vendor_id="shop_08",
        shop_name="IRONWORKS HARDWARE",
        tagline="Tools & Industrial Supply",
        address="Plot 12 Autonagar, Visakhapatnam",
        gstin="37AABCI2940F1Z3",
        currency="INR",
        font_path=r"C:\Windows\Fonts\consola.ttf",
        paper_rgb=(244, 246, 248),
        accent_rgb=(40, 75, 100),
        layout_style="modern_box",
        catalog=[("Steel Claw Hammer", 320.0, 460.0), ("PTFE Seal Tape", 45.0, 80.0), ("LED Work Lamp", 580.0, 840.0), ("Hex Allen Key Set", 260.0, 390.0)],
    ),
    VendorTemplate(
        vendor_id="shop_09",
        shop_name="CRUMB & SUGAR BAKERY",
        tagline="Fresh Cakes & Pastries",
        address="55 Jubilee Hills, Hyderabad",
        gstin="36AABCC4901H1Z6",
        currency="INR",
        font_path=r"C:\Windows\Fonts\lucon.ttf",
        paper_rgb=(253, 246, 248),
        accent_rgb=(165, 42, 85),
        layout_style="compact_pos",
        catalog=[("Dark Truffle Slice", 140.0, 195.0), ("Blueberry Muffin", 95.0, 135.0), ("Sourdough Loaf", 160.0, 220.0), ("Cinnamon Roll", 110.0, 155.0)],
    ),
    VendorTemplate(
        vendor_id="shop_10",
        shop_name="SWIFTPOST LOGISTICS",
        tagline="Express Parcel & Freight",
        address="210 Station Road, Secunderabad",
        gstin="36AABCS8145Q1Z0",
        currency="INR",
        font_path=r"C:\Windows\Fonts\cour.ttf",
        paper_rgb=(247, 249, 252),
        accent_rgb=(20, 80, 130),
        layout_style="classic",
        catalog=[("Domestic Express 1kg", 140.0, 210.0), ("Bubble Wrap Roll", 120.0, 180.0), ("Corrugated Box L", 85.0, 130.0), ("Insured Dispatch Fee", 95.0, 160.0)],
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


def generate_vendor_receipt_set(
    per_shop: int = 30,
    out_root: Path = Path("data/vendor_receipts"),
    seed: int = 2026,
) -> Path:
    images_dir = out_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for shop_idx, template in enumerate(VENDOR_TEMPLATES):
        for item_idx in range(per_shop):
            rec_seed = seed + shop_idx * 1000 + item_idx
            clean_bgr, gt = render_synthetic_receipt(template, seed=rec_seed)
            degraded_bgr, _, deg_meta = apply_degradation(clean_bgr, None, seed=rec_seed + 500)

            sample_id = f"{template.vendor_id}_{item_idx:03d}"
            img_rel = f"data/vendor_receipts/images/{sample_id}.jpg"
            cv2.imwrite(
                str(images_dir / f"{sample_id}.jpg"),
                degraded_bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), deg_meta["jpeg_quality"]],
            )

            rows.append({
                "sample_id": sample_id,
                "vendor_id": template.vendor_id,
                "vendor": gt["vendor"],
                "date": gt["date"],
                "total": gt["total"],
                "invoice_no": gt["invoice_no"],
                "image_path": img_rel,
                "jpeg_quality": deg_meta["jpeg_quality"],
            })

    labels_path = out_root / "labels.csv"
    with open(labels_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sample_id", "vendor_id", "vendor", "date", "total", "invoice_no", "image_path", "jpeg_quality"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} genuine vendor receipts ({per_shop}/shop x {len(VENDOR_TEMPLATES)} shops) -> {labels_path}")
    return labels_path


if __name__ == "__main__":
    generate_vendor_receipt_set(per_shop=30)