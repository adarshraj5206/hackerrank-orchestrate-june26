import base64

from io import BytesIO
from pathlib import Path
from typing import Dict, List, Tuple, Any
from PIL import Image

def resolve_image_path(raw_path: str, base_dir: Path) -> Path:
    """
    Resolves the image path. Checks if it is already absolute, relative to 
    the workspace, or relative to the dataset/ folder.
    """
    p = Path(raw_path)
    if p.is_absolute():
        return p
    
    # Try resolving relative to workspace root
    opt1 = base_dir / p
    if opt1.exists():
        return opt1
    
    # Try resolving relative to dataset directory
    opt2 = base_dir / "dataset" / p
    if opt2.exists():
        return opt2
        
    return opt1  # Return default path if not found

class ImageProcessor:
    """Handles image validation, optimization, and VLM payload generation."""
    
    def __init__(self, base_dir: Path, max_dimension: int = 1024):
        self.base_dir = base_dir
        self.max_dimension = max_dimension

    def validate_and_encode(self, raw_path_list: str) -> Dict[str, Any]:
        """
        Parses semicolon-separated image paths, loads and validates each image,
        resizes if necessary, and returns a list of base64 payloads along with validity status.
        """
        paths = [p.strip() for p in raw_path_list.split(";") if p.strip()]
        
        valid_list = []
        payloads = []
        errors = []
        image_ids = []
        
        for path_str in paths:
            img_path = resolve_image_path(path_str, self.base_dir)
            img_id = img_path.stem  # e.g., 'img_1'
            image_ids.append(img_id)
            
            if not img_path.exists():
                errors.append(f"Image not found at path: {path_str}")
                valid_list.append(False)
                continue
                
            try:
                # Open with Pillow to verify readability
                with Image.open(img_path) as img:
                    img.verify()  # Fast verification of structural corruption
                
                # Reopen to process (resize and encode)
                with Image.open(img_path) as img:
                    # Convert palette or RGBA to RGB (required for JPEGs)
                    if img.mode not in ("RGB", "L"):
                        img = img.convert("RGB")
                    
                    # Optimize/Resize if dimensions exceed max_dimension
                    width, height = img.size
                    if max(width, height) > self.max_dimension:
                        if width > height:
                            new_w = self.max_dimension
                            new_h = int(height * (self.max_dimension / width))
                        else:
                            new_h = self.max_dimension
                            new_w = int(width * (self.max_dimension / height))
                        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    
                    # Determine MIME type
                    mime_type = "image/jpeg"
                    fmt = "JPEG"
                    ext = img_path.suffix.lower()
                    if ext in (".png", ".png"):
                        mime_type = "image/png"
                        fmt = "PNG"
                    
                    # Save to bytes buffer
                    buffered = BytesIO()
                    img.save(buffered, format=fmt, quality=85)
                    img_bytes = buffered.getvalue()
                    
                    # Encode to base64
                    b64_str = base64.b64encode(img_bytes).decode("utf-8")
                    
                    payloads.append({
                        "id": img_id,
                        "base64": b64_str,
                        "mime_type": mime_type,
                        "width": img.width,
                        "height": img.height
                    })
                    valid_list.append(True)
                    
            except Exception as e:
                errors.append(f"Corrupted or invalid image file {path_str}: {e}")
                valid_list.append(False)

        # The image set is valid if we have at least one successfully processed image
        # and no severe corruption of all files.
        overall_valid = len(payloads) > 0 and all(valid_list)

        return {
            "valid_image": overall_valid,
            "image_ids": image_ids,
            "payloads": payloads,
            "errors": errors,
            "valid_list": valid_list
        }
