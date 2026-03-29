import os
import math
import fitz  # PyMuPDF
from PIL import Image

# 2026 Gemini API Pricing (USD per 1 Million Tokens)
PRICING = {
    "Gemini 3 Pro": {"input": 2.00, "output": 12.00},
    "Gemini 3 Flash": {"input": 0.50, "output": 3.00},
    "Gemini 2.5 Pro": {"input": 1.25, "output": 10.00},
    "Gemini 2.5 Flash": {"input": 0.30, "output": 2.50},
    "Gemini 2.5 Flash-Lite": {"input": 0.10, "output": 0.40},
}

def calculate_tokens(width, height):
    """Applies 2026 tiling logic: 768px tiles + 1 global tile."""
    if width <= 384 and height <= 384:
        return 258
    
    # Cap dimensions at 3072px (Gemini's internal limit before downscaling)
    max_dim = max(width, height)
    if max_dim > 3072:
        scale = 3072 / max_dim
        width, height = int(width * scale), int(height * scale)

    # Calculate tiles (768x768 grid)
    tiles_w = math.ceil(width / 768)
    tiles_h = math.ceil(height / 768)
    
    return (tiles_w * tiles_h + 1) * 258

def get_image_dims(path):
    with Image.open(path) as img:
        return img.size

def get_pdf_dims(path):
    """Gets dimensions of the first page. Assumes 300 DPI rendering for OCR."""
    doc = fitz.open(path)
    if len(doc) == 0: return 0, 0
    page = doc[0]
    # PDFs use points (1/72 inch). We convert to pixels at 300 DPI for accuracy.
    zoom = 300 / 72 
    mat = fitz.Matrix(zoom, zoom)
    rect = page.get_bbox_log()[0] if hasattr(page, 'get_bbox_log') else page.rect
    width, height = rect.width * zoom, rect.height * zoom
    doc.close()
    return width, height

def run_recursive_estimate(root_folder):
    total_tokens = 0
    file_stats = []

    print(f"{'File Type':<10} | {'Tokens':<8} | {'Path'}")
    print("-" * 60)

    for root, dirs, files in os.walk(root_folder):
        for file in files:
            path = os.path.join(root, file)
            ext = file.lower()
            tokens = 0
            
            try:
                if ext.endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    w, h = get_image_dims(path)
                    tokens = calculate_tokens(w, h)
                elif ext.endswith('.pdf'):
                    w, h = get_pdf_dims(path)
                    tokens = calculate_tokens(w, h)
                
                if tokens > 0:
                    total_tokens += tokens
                    file_stats.append(tokens)
                    print(f"{ext.split('.')[-1].upper():<10} | {tokens:<8,} | {path}")
            except Exception as e:
                print(f"Error processing {file}: {e}")

    print("\n" + "="*50)
    print(f"TOTAL ANALYSIS ({len(file_stats)} files found)")
    print(f"Total Input Tokens: {total_tokens:,}")
    print("="*50)

    for model, rates in PRICING.items():
        # Input cost (image tokens)
        in_cost = (total_tokens / 1_000_000) * rates["input"]
        print(f"{model:<22} | Cost: ${in_cost:,.4f}")

# Example Usage:
run_recursive_estimate("/Users/mtb/Dropbox (Personal)/Research/collaborations/mike_payton_william/全国检察院概览/2026_ocrs")