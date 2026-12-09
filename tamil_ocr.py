
import os
import pytesseract
from PIL import Image
from docx import Document

# Screenshot folder
folder_path = r"C:\Users\Dell\OneDrive\Desktop\screenshots"

# Create Word document
doc = Document()
doc.add_heading("Tamil OCR Extracted Text", 0)

# Supported image formats
extensions = (".png", ".jpg", ".jpeg")

# Process images in filename order
files = sorted(
    f for f in os.listdir(folder_path)
    if f.lower().endswith(extensions)
)

for index, filename in enumerate(files, 1):
    image_path = os.path.join(folder_path, filename)

    image = Image.open(image_path)

    # Extract Tamil text
    text = pytesseract.image_to_string(
        image,
        lang="tam"
    )

    doc.add_heading(f"Screenshot {index}: {filename}", level=2)
    doc.add_paragraph(text)

    print(f"Processed: {filename}")

# Save single Word document
doc.save("Tamil_Extracted_Text.docx")

print("OCR Completed Successfully!")
