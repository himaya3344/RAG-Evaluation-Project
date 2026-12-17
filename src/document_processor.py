
import pymupdf
import os
import json

# Get the project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# PDF folder
DOCUMENTS_FOLDER = os.path.join(BASE_DIR, "documents")

# Output folder
DATA_FOLDER = os.path.join(BASE_DIR, "data")

# Create data folder if it doesn't exist
os.makedirs(DATA_FOLDER, exist_ok=True)

# Store extracted information
all_documents = []

# Read all PDF files
for filename in os.listdir(DOCUMENTS_FOLDER):

    if filename.lower().endswith(".pdf"):

        file_path = os.path.join(DOCUMENTS_FOLDER, filename)

        # Open PDF
        pdf = pymupdf.open(file_path)

        print(f"\nProcessing: {filename}")

        # Extract text from each page
        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text").strip()

            if text:

                document = {
                    "document_id": filename.split("_")[0],
                    "filename": filename,
                    "page_number": page_number,
                    "content": text
                }

                all_documents.append(document)

        pdf.close()

# Save extracted text as JSON
output_path = os.path.join(DATA_FOLDER, "extracted_documents.json")

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(all_documents, file, indent=4, ensure_ascii=False)

print("\n--------------------------------")
print("PDF EXTRACTION COMPLETED")
print("--------------------------------")

print("Total extracted pages:", len(all_documents))
print("Output saved to:", output_path)
