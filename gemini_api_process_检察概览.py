import os
import json
import time
from google import genai
from google.genai import types
from pydantic import BaseModel
from typing import List, Optional

# --- 1. CONFIGURATION ---
API_KEY = "AIzaSyBW1aPQR-cRxYWuULYp9fb5TAKC97gSba0" # Your API Key

# THE FIX: We set a 600,000ms (10 minute) global timeout.
# This prevents the "1s deadline" error and gives 15MB images plenty of time.
client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(
        api_version='v1beta',
        timeout=600000 
    )
)

# --- 2. SCHEMA DEFINITION ---
class BoundingBox(BaseModel):
    box_2d: List[int]

class PageObject(BaseModel):
    id: int
    label: str
    text_content: str
    table_rows: Optional[List[List[str]]] = None
    box: BoundingBox

class PageMetadata(BaseModel):
    layout_type: str
    section_4_split_detected: bool
    procuracy_split_detected: bool

class PageAnalysis(BaseModel):
    filename: str
    metadata: PageMetadata
    objects: List[PageObject]

# --- 3. THE EXTRACTION FUNCTION ---
def process_procuracy_page(file_path):
    filename = os.path.basename(file_path)
    
    # UPLOAD: Using the File API for 15MB+ stability
    print(f" (Uploading {os.path.getsize(file_path)//1024//1024}MB...) ", end="", flush=True)
    myfile = client.files.upload(file=file_path)
    
    # WAIT: Polling for 'ACTIVE' state
    while myfile.state.name == "PROCESSING":
        time.sleep(2)
        myfile = client.files.get(name=myfile.name)

    prompt = f"""
    Analyze the image '{filename}' from a Chinese Procuracy Encyclopedia.

    PHASE 1: LAYOUT ASSESSMENT
    - Determine "single_page" or "double_page_spread". Process Left then Right.

    PHASE 2: READING ORDER (THE HORIZONTAL SPLIT RULE)
    - Default: Two columns. 
    - RESET TRIGGER: The column flow MUST reset to a full-width stack when you hit:
        1. A new Procuracy Name header (ends in 人民检察院).
        2. Section 4 Header: "四、检察工作概况".
        3. A Table Title or Table.

    PHASE 3: DATA EXTRACTION
    - Extract ALL text into 'text_content' for non-table objects.
    - For 'table' objects, populate 'table_rows' with grid data.
    """

    try:
        # GENERATE: Using the file reference
        response = client.models.generate_content(
            model="gemini-2.5-pro", 
            contents=[myfile, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=PageAnalysis,
            )
        )
        # CLEANUP: Delete from cloud storage after success
        client.files.delete(name=myfile.name)
        return response.parsed

    except Exception as e:
        # Emergency cleanup if Gemini fails
        try:
            client.files.delete(name=myfile.name)
        except:
            pass
        raise e

# --- 4. EXECUTION ENGINE (Recursive + Resume) ---
def main(target_directory):
    image_paths = []
    for root, _, files in os.walk(target_directory):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_paths.append(os.path.join(root, file))
    
    image_paths.sort()
    total = len(image_paths)

    for idx, path in enumerate(image_paths, 1):
        json_path = os.path.splitext(path)[0] + ".json"
        if os.path.exists(json_path):
            continue

        print(f"[{idx}/{total}] 🧠 Analyzing: {os.path.basename(path)}...", end="", flush=True)
        
        try:
            start_time = time.time()
            result = process_procuracy_page(path)
            
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(result.model_dump(), f, ensure_ascii=False, indent=2)
                
            print(f" ✅ ({time.time() - start_time:.1f}s)")

        except Exception as e:
            print(f" ❌ FAILED: {str(e)}")
            time.sleep(5) # Cooldown on failure

if __name__ == "__main__":
    # Point this to your folder of high-res scans
    DATA_FOLDER = "/Users/mtb/Dropbox (Personal)/Research/collaborations/mike_payton_william/全国检察院概览/2026_ocrs/raws/vol1_p0208_0453" 
    main(DATA_FOLDER)