"""
Multimodal Document Chunker using LangChain
Split parsed PDF content into semantic chunks with image associations.
"""

import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from langchain_core.documents import Document
from langchain_text_splitters import TextSplitter


class WarningLightChunker(TextSplitter):
    """
    Custom LangChain TextSplitter for Mercedes-Benz warning light documents.
    Splits content by warning light entries and associates images.
    """
    
    # Pattern to match warning light titles
    TITLE_PATTERN = r"Mercedes-Benz\s+([A-Za-z\s\(\)/]+)\s+Warning\s+Light"
    
    # Pattern to match FAQ questions
    FAQ_PATTERN = r"(Can I (?:still )?drive with my .+\?)"
    
    def __init__(
        self,
        min_chunk_size: int = 100,
        **kwargs
    ):
        """
        Initialize the chunker.
        
        Args:
            min_chunk_size: Minimum characters for a valid chunk
        """
        super().__init__(**kwargs)
        self.min_chunk_size = min_chunk_size
        self.logger = logging.getLogger("WarningLightChunker")
    
    def split_text(self, text: str) -> List[str]:
        """
        Split text by warning light entries.
        
        Args:
            text: Full document text
            
        Returns:
            List of text chunks
        """
        # Find all warning light titles
        matches = list(re.finditer(self.TITLE_PATTERN, text, re.IGNORECASE))
        
        if not matches:
            # No warning lights found, return original text
            return [text] if len(text) >= self.min_chunk_size else []
        
        chunks = []
        
        for i, match in enumerate(matches):
            start = match.start()
            
            # End is either the start of next match or end of text
            if i + 1 < len(matches):
                end = matches[i + 1].start()
            else:
                end = len(text)
            
            chunk_text = text[start:end].strip()
            
            # Clean up the chunk
            chunk_text = self._clean_chunk(chunk_text)
            
            if len(chunk_text) >= self.min_chunk_size:
                chunks.append(chunk_text)
        
        return chunks
    
    def _clean_chunk(self, text: str) -> str:
        """
        Clean up chunk text by removing headers, footers, URLs.
        
        Args:
            text: Raw chunk text
            
        Returns:
            Cleaned text
        """
        # Remove date/time headers
        text = re.sub(r"\d{2}/\d{2}/\d{4},\s*\d{2}:\d{2}\s*", "", text)
        
        # Remove page URLs
        text = re.sub(r"https?://[^\s]+", "", text)
        
        # Remove page numbers like "1/13", "2/13"
        text = re.sub(r"\d+/\d+\s*$", "", text, flags=re.MULTILINE)
        
        # Remove "Mercedes-Benz South West" repeated header
        text = re.sub(
            r"Mercedes-Benz Dashboard Warning Lights - What Do They Mean\? \| Mercedes-Benz South West\s*",
            "",
            text
        )
        
        # Clean up extra whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text.strip()
        
        return text


class MultimodalChunker:
    """
    Chunker that combines text and images into multimodal documents.
    Uses LangChain Document format for compatibility.
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize the multimodal chunker.
        
        Args:
            config_path: Path to configuration file
        """
        self.logger = logging.getLogger("MultimodalChunker")
        self.text_chunker = WarningLightChunker()
    
    def chunk_parsed_document(
        self,
        content_json_path: str,
        images_json_path: str,
    ) -> List[Document]:
        """
        Create multimodal chunks from parsed PDF content.
        
        Args:
            content_json_path: Path to _content.json file
            images_json_path: Path to _images.json file
            
        Returns:
            List of LangChain Document objects with multimodal metadata
        """
        # Load parsed content
        with open(content_json_path, "r", encoding="utf-8") as f:
            content_list = json.load(f)
        
        with open(images_json_path, "r", encoding="utf-8") as f:
            images_list = json.load(f)
        
        # Organize content by page
        pages_text = {}
        pages_images = {}
        
        for item in content_list:
            page = item["page"]
            if item["type"] == "text":
                pages_text[page] = item["content"]
            elif item["type"] == "image":
                if page not in pages_images:
                    pages_images[page] = []
                pages_images[page].append(item)
        
        # Filter images: only keep 250x250 icons (skip banners)
        icon_images = [
            img for img in images_list
            if img["width"] == 250 and img["height"] == 250
        ]
        
        self.logger.info(f"Found {len(icon_images)} warning light icons")
        
        # Combine all text for splitting
        full_text = "\n\n".join(
            pages_text.get(p, "") for p in sorted(pages_text.keys())
        )
        
        # Split text by warning light entries
        text_chunks = self.text_chunker.split_text(full_text)
        
        self.logger.info(f"Split into {len(text_chunks)} warning light chunks")
        
        # Match images to chunks
        documents = self._match_images_to_chunks(text_chunks, icon_images)
        
        return documents
    
    def _match_images_to_chunks(
        self,
        text_chunks: List[str],
        images: List[Dict],
    ) -> List[Document]:
        """
        Match images to text chunks based on order.
        
        Args:
            text_chunks: List of text chunks
            images: List of image metadata
            
        Returns:
            List of LangChain Documents with matched images
        """
        documents = []
        
        # Sort images by page and index
        sorted_images = sorted(images, key=lambda x: (x["page"], x.get("index", 0)))
        
        for i, chunk_text in enumerate(text_chunks):
            # Extract warning light name from chunk
            title_match = re.search(
                WarningLightChunker.TITLE_PATTERN,
                chunk_text,
                re.IGNORECASE
            )
            warning_name = title_match.group(0) if title_match else f"Warning Light {i+1}"
            
            # Extract FAQ if present
            faq_match = re.search(
                WarningLightChunker.FAQ_PATTERN,
                chunk_text,
                re.IGNORECASE
            )
            faq_question = faq_match.group(1) if faq_match else None
            
            # Match image (images are in same order as text chunks)
            image_data = None
            if i < len(sorted_images):
                image_data = sorted_images[i]
            
            # Create metadata
            metadata = {
                "chunk_index": i,
                "warning_name": warning_name,
                "has_image": image_data is not None,
                "faq_question": faq_question,
            }
            
            if image_data:
                metadata["image_path"] = image_data["path"]
                metadata["image_filename"] = image_data["filename"]
                metadata["image_width"] = image_data["width"]
                metadata["image_height"] = image_data["height"]
                metadata["image_page"] = image_data["page"]
            
            # Create LangChain Document
            doc = Document(
                page_content=chunk_text,
                metadata=metadata
            )
            
            documents.append(doc)
        
        return documents
    
    def chunk_directory(
        self,
        parsed_dir: str,
    ) -> List[Document]:
        """
        Chunk all parsed documents in a directory.
        
        Args:
            parsed_dir: Directory containing parsed PDF outputs
            
        Returns:
            List of all Document chunks
        """
        parsed_path = Path(parsed_dir)
        all_documents = []
        
        # Find all content.json files
        for content_file in parsed_path.rglob("*_content.json"):
            # Find corresponding images.json
            images_file = content_file.parent / content_file.name.replace(
                "_content.json", "_images.json"
            )
            
            if images_file.exists():
                self.logger.info(f"Processing: {content_file.parent.name}")
                
                docs = self.chunk_parsed_document(
                    str(content_file),
                    str(images_file)
                )
                
                # Add source document info to metadata
                for doc in docs:
                    doc.metadata["source_document"] = content_file.parent.name
                
                all_documents.extend(docs)
            else:
                self.logger.warning(f"No images.json found for {content_file}")
        
        return all_documents
    
    def save_chunks(
        self,
        documents: List[Document],
        output_path: str,
    ):
        """
        Save chunks to JSON file for later use.
        
        Args:
            documents: List of Document objects
            output_path: Path to save JSON file
        """
        chunks_data = []
        
        for doc in documents:
            chunks_data.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
            })
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(chunks_data, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"Saved {len(chunks_data)} chunks to {output_path}")
    
    @staticmethod
    def load_chunks(chunks_path: str) -> List[Document]:
        """
        Load chunks from JSON file.
        
        Args:
            chunks_path: Path to chunks JSON file
            
        Returns:
            List of Document objects
        """
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks_data = json.load(f)
        
        documents = []
        for chunk in chunks_data:
            doc = Document(
                page_content=chunk["content"],
                metadata=chunk["metadata"]
            )
            documents.append(doc)
        
        return documents


def main():
    """Demo chunking functionality"""
    import argparse
    
    logging.basicConfig(level=logging.INFO)
    
    parser = argparse.ArgumentParser(description="Multimodal Document Chunker")
    parser.add_argument(
        "--parsed-dir",
        type=str,
        default="data/parsed",
        help="Directory containing parsed PDF outputs"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/chunks.json",
        help="Output path for chunks JSON"
    )
    
    args = parser.parse_args()
    
    # Initialize chunker
    chunker = MultimodalChunker()
    
    # Process all parsed documents
    documents = chunker.chunk_directory(args.parsed_dir)
    
    print(f"\n✅ Created {len(documents)} multimodal chunks")
    
    # Show sample
    if documents:
        print("\n📋 Sample chunk:")
        print("-" * 50)
        sample = documents[0]
        print(f"Warning: {sample.metadata.get('warning_name', 'N/A')}")
        print(f"Has image: {sample.metadata.get('has_image', False)}")
        if sample.metadata.get('image_path'):
            print(f"Image: {sample.metadata['image_filename']}")
        print(f"Content preview: {sample.page_content[:200]}...")
    
    # Save chunks
    chunker.save_chunks(documents, args.output)
    print(f"\n📁 Chunks saved to: {args.output}")


if __name__ == "__main__":
    main()

