"""
PDF Parser Module
Parse PDF files to extract text, tables, and embedded images.
Uses pdfplumber for text/tables and PyMuPDF for image extraction.
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List

import yaml
import pdfplumber
import fitz  # PyMuPDF


class PDFParser:
    """PDF Parser using pdfplumber + PyMuPDF"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize the PDF parser.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.logger = self._setup_logging()
        
        # Ensure output directory exists
        self.output_dir = Path(self.config["paths"]["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration file"""
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging"""
        logger = logging.getLogger("PDFParser")
        logger.setLevel(self.config.get("logging", {}).get("level", "INFO"))
        
        # Avoid adding multiple handlers
        if not logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            ))
            logger.addHandler(handler)
        
        return logger
    
    def parse_pdf(
        self, 
        pdf_path: str,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Parse a single PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            output_dir: Output directory for results
            
        Returns:
            Dictionary containing:
            - markdown: Markdown formatted text content
            - pages: List of page contents
            - images: List of extracted images with metadata
            - tables: List of extracted tables
            - metadata: PDF metadata
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        self.logger.info(f"Starting to parse PDF: {pdf_path.name}")
        
        # Determine output directory
        out_dir = Path(output_dir) if output_dir else self.output_dir
        pdf_output_dir = out_dir / pdf_path.stem
        pdf_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Images output directory
        images_dir = pdf_output_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # Step 1: Extract text and tables with pdfplumber
            text_result = self._extract_text_and_tables(pdf_path)
            
            # Step 2: Extract embedded images with PyMuPDF
            images = self._extract_images(pdf_path, images_dir)
            
            # Step 3: Build final result
            result = {
                "markdown": text_result["markdown"],
                "pages": text_result["pages"],
                "content_list": self._build_content_list(text_result["pages"], images),
                "tables": text_result["tables"],
                "images": images,
                "metadata": {
                    "page_count": text_result["page_count"],
                    "table_count": len(text_result["tables"]),
                    "image_count": len(images),
                    "total_text_length": text_result["total_text_length"],
                    "has_tables": len(text_result["tables"]) > 0,
                    "has_images": len(images) > 0,
                }
            }
            
            # Save results
            self._save_results(result, pdf_output_dir, pdf_path.stem)
            
            self.logger.info(f"PDF parsing completed: {pdf_path.name}")
            return result
            
        except Exception as e:
            self.logger.error(f"Error parsing PDF: {e}")
            raise
    
    def _extract_text_and_tables(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Extract text and tables using pdfplumber.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Dictionary with markdown, pages, tables, and stats
        """
        markdown_parts = []
        pages_content = []
        tables = []
        
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            self.logger.info(f"PDF has {total_pages} pages")
            
            for page_num, page in enumerate(pdf.pages, 1):
                self.logger.info(f"Extracting text from page {page_num}/{total_pages}")
                
                page_data = {
                    "page_number": page_num,
                    "width": page.width,
                    "height": page.height,
                    "text": "",
                    "tables": [],
                }
                
                # Extract text
                text = page.extract_text() or ""
                page_data["text"] = text
                
                if text.strip():
                    markdown_parts.append(f"\n## Page {page_num}\n")
                    markdown_parts.append(f"\n{text}\n")
                
                # Extract tables
                page_tables = page.extract_tables()
                if page_tables:
                    for table_idx, table in enumerate(page_tables):
                        if table:
                            table_data = {
                                "page": page_num,
                                "index": len(tables),
                                "data": table,
                            }
                            tables.append(table_data)
                            page_data["tables"].append(table_data)
                            
                            # Convert table to markdown
                            md_table = self._table_to_markdown(table)
                            markdown_parts.append(f"\n{md_table}\n")
                
                pages_content.append(page_data)
                markdown_parts.append("\n---\n")
        
        total_text_length = sum(len(p["text"]) for p in pages_content)
        
        return {
            "markdown": "".join(markdown_parts),
            "pages": pages_content,
            "tables": tables,
            "page_count": len(pages_content),
            "total_text_length": total_text_length,
        }
    
    def _extract_images(self, pdf_path: Path, images_dir: Path) -> List[Dict[str, Any]]:
        """
        Extract embedded images using PyMuPDF.
        
        Args:
            pdf_path: Path to PDF file
            images_dir: Directory to save extracted images
            
        Returns:
            List of image info dictionaries
        """
        images = []
        
        doc = fitz.open(pdf_path)
        self.logger.info(f"Extracting images from {len(doc)} pages...")
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            image_list = page.get_images(full=True)
            
            for img_idx, img_info in enumerate(image_list):
                xref = img_info[0]  # Image XREF
                
                try:
                    # Extract image
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]
                    width = base_image["width"]
                    height = base_image["height"]
                    
                    # Skip very small images (likely icons or artifacts)
                    if width < 10 or height < 10:
                        continue
                    
                    # Save image
                    image_filename = f"img_p{page_num + 1}_{img_idx + 1:03d}.{image_ext}"
                    image_path = images_dir / image_filename
                    
                    with open(image_path, "wb") as f:
                        f.write(image_bytes)
                    
                    images.append({
                        "page": page_num + 1,
                        "index": len(images),
                        "xref": xref,
                        "path": str(image_path),
                        "filename": image_filename,
                        "width": width,
                        "height": height,
                        "format": image_ext,
                        "size_bytes": len(image_bytes),
                    })
                    
                except Exception as e:
                    self.logger.warning(f"Failed to extract image {xref} on page {page_num + 1}: {e}")
                    continue
        
        doc.close()
        self.logger.info(f"Extracted {len(images)} images")
        
        return images
    
    def _build_content_list(
        self, 
        pages: List[Dict], 
        images: List[Dict]
    ) -> List[Dict[str, Any]]:
        """
        Build a unified content list combining text and images.
        
        Args:
            pages: List of page text data
            images: List of image data
            
        Returns:
            Unified content list sorted by page
        """
        content_list = []
        
        # Add text content
        for page in pages:
            if page["text"].strip():
                content_list.append({
                    "type": "text",
                    "page": page["page_number"],
                    "content": page["text"],
                })
        
        # Add image content
        for img in images:
            content_list.append({
                "type": "image",
                "page": img["page"],
                "path": img["path"],
                "filename": img["filename"],
                "width": img["width"],
                "height": img["height"],
            })
        
        # Sort by page number
        content_list.sort(key=lambda x: x["page"])
        
        return content_list
    
    def _table_to_markdown(self, table: List[List]) -> str:
        """
        Convert a table (list of lists) to Markdown format.
        
        Args:
            table: Table data as list of rows
            
        Returns:
            Markdown formatted table string
        """
        if not table or not table[0]:
            return ""
        
        def clean_cell(cell):
            if cell is None:
                return ""
            return str(cell).replace("\n", " ").replace("|", "\\|").strip()
        
        lines = []
        
        # Header row
        header = [clean_cell(cell) for cell in table[0]]
        lines.append("| " + " | ".join(header) + " |")
        
        # Separator
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        
        # Data rows
        for row in table[1:]:
            cells = [clean_cell(cell) for cell in row]
            while len(cells) < len(header):
                cells.append("")
            lines.append("| " + " | ".join(cells[:len(header)]) + " |")
        
        return "\n".join(lines)
    
    def _save_results(
        self, 
        result: Dict[str, Any], 
        output_dir: Path,
        pdf_name: str
    ):
        """Save parsing results to files"""
        # Save Markdown
        md_path = output_dir / f"{pdf_name}.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(result["markdown"])
        self.logger.info(f"Markdown saved: {md_path}")
        
        # Save content list (for RAG)
        content_path = output_dir / f"{pdf_name}_content.json"
        with open(content_path, "w", encoding="utf-8") as f:
            json.dump(result["content_list"], f, ensure_ascii=False, indent=2)
        self.logger.info(f"Content list saved: {content_path}")
        
        # Save tables
        if result["tables"]:
            tables_path = output_dir / f"{pdf_name}_tables.json"
            with open(tables_path, "w", encoding="utf-8") as f:
                json.dump(result["tables"], f, ensure_ascii=False, indent=2)
            self.logger.info(f"Tables saved: {tables_path}")
        
        # Save images list
        if result["images"]:
            images_path = output_dir / f"{pdf_name}_images.json"
            with open(images_path, "w", encoding="utf-8") as f:
                json.dump(result["images"], f, ensure_ascii=False, indent=2)
            self.logger.info(f"Images list saved: {images_path}")
        
        # Save metadata
        meta_path = output_dir / f"{pdf_name}_metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(result["metadata"], f, ensure_ascii=False, indent=2)
        self.logger.info(f"Metadata saved: {meta_path}")
    
    def parse_directory(self, pdf_dir: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Parse all PDF files in a directory.
        
        Args:
            pdf_dir: Directory containing PDF files
            
        Returns:
            List of parsing results for all PDFs
        """
        dir_path = Path(pdf_dir) if pdf_dir else Path(self.config["paths"]["pdf_dir"])
        
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {dir_path}")
        
        pdf_files = list(dir_path.glob("*.pdf"))
        self.logger.info(f"Found {len(pdf_files)} PDF files")
        
        results = []
        for pdf_path in pdf_files:
            try:
                result = self.parse_pdf(str(pdf_path))
                result["source_file"] = str(pdf_path)
                results.append(result)
            except Exception as e:
                self.logger.error(f"Failed to parse {pdf_path.name}: {e}")
                continue
        
        return results


def main():
    """Command line entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="PDF Parser (pdfplumber + PyMuPDF)")
    parser.add_argument(
        "--pdf", 
        type=str, 
        help="Path to a single PDF file"
    )
    parser.add_argument(
        "--dir", 
        type=str, 
        help="Directory containing PDF files"
    )
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output directory"
    )
    
    args = parser.parse_args()
    
    # Initialize parser
    pdf_parser = PDFParser(config_path=args.config)
    
    if args.pdf:
        # Parse single file
        result = pdf_parser.parse_pdf(args.pdf, output_dir=args.output)
        print(f"\n✅ Parsing completed!")
        print(f"   - Pages: {result['metadata']['page_count']}")
        print(f"   - Tables: {result['metadata']['table_count']}")
        print(f"   - Images: {result['metadata']['image_count']}")
        print(f"   - Text length: {result['metadata']['total_text_length']} chars")
        
    elif args.dir:
        # Parse directory
        results = pdf_parser.parse_directory(args.dir)
        print(f"\n✅ Parsed {len(results)} PDF files")
    else:
        # Parse default directory from config
        results = pdf_parser.parse_directory()
        print(f"\n✅ Parsed {len(results)} PDF files")


if __name__ == "__main__":
    main()
