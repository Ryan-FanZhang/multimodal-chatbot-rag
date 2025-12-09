"""
Multimodal Embedder Module
Generate embeddings for text and images using OpenAI APIs.
- Text: OpenAI text-embedding-3-small
- Images: GPT-4o Vision generates descriptions → then text embedding
"""

import os
import json
import base64
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from openai import OpenAI


class MultimodalEmbedder:
    """
    Embedder that handles both text and images.
    Images are converted to descriptions via GPT-4o, then embedded as text.
    """
    
    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        embedding_model: str = "text-embedding-ada-002",
        vision_model: str = "gpt-5 mini",
        persist_directory: str = "data/vectorstore",
    ):
        """
        Initialize the multimodal embedder.
        
        Args:
            openai_api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            embedding_model: OpenAI embedding model name
            vision_model: OpenAI vision model for image descriptions
            persist_directory: Directory to persist vector store
        """
        self.logger = logging.getLogger("MultimodalEmbedder")
        
        # Get API key
        self.api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not found. "
                "Set OPENAI_API_KEY environment variable or pass openai_api_key parameter."
            )
        
        # Initialize OpenAI client for vision
        self.openai_client = OpenAI(api_key=self.api_key)
        self.vision_model = vision_model
        
        # Initialize LangChain embeddings
        self.embeddings = OpenAIEmbeddings(
            model=embedding_model,
            openai_api_key=self.api_key,
        )
        
        # Vector store directory
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        self.vectorstore = None
    
    def _encode_image_to_base64(self, image_path: str) -> Optional[str]:
        """
        Encode an image file to base64 string.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Base64 encoded string or None if file not found
        """
        path = Path(image_path)
        if not path.exists():
            self.logger.warning(f"Image not found: {image_path}")
            return None
        
        with open(path, "rb") as f:
            return base64.standard_b64encode(f.read()).decode("utf-8")
    
    def _get_image_media_type(self, image_path: str) -> str:
        """Get media type based on file extension."""
        ext = Path(image_path).suffix.lower()
        media_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        return media_types.get(ext, "image/png")
    
    def generate_image_description(
        self,
        image_path: str,
        context: str = "",
    ) -> str:
        """
        Generate a description of an image using GPT-4o Vision.
        
        Args:
            image_path: Path to the image file
            context: Optional context about the image (e.g., warning light name)
            
        Returns:
            Text description of the image
        """
        # Encode image
        image_base64 = self._encode_image_to_base64(image_path)
        if not image_base64:
            return ""
        
        media_type = self._get_image_media_type(image_path)
        
        # Build prompt
        if context:
            prompt = f"""Describe this dashboard warning light icon in detail. 
Context: This is related to "{context}".

Please describe:
1. The shape and color of the icon
2. What symbols or elements are shown
3. What this warning light typically indicates

Keep the description concise but informative (2-3 sentences)."""
        else:
            prompt = """Describe this dashboard warning light icon in detail.
Include the shape, color, and what symbols are shown.
Keep the description concise (2-3 sentences)."""
        
        try:
            response = self.openai_client.chat.completions.create(
                model=self.vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{media_type};base64,{image_base64}",
                                    "detail": "low",  # Use low detail to save tokens
                                },
                            },
                        ],
                    }
                ],
                max_tokens=200,
            )
            
            description = response.choices[0].message.content
            self.logger.info(f"Generated description for {Path(image_path).name}")
            return description
            
        except Exception as e:
            self.logger.error(f"Failed to generate image description: {e}")
            return ""
    
    def process_chunks(
        self,
        chunks_path: str,
        generate_image_descriptions: bool = True,
    ) -> List[Document]:
        """
        Process chunks and generate embeddings.
        
        Args:
            chunks_path: Path to chunks.json file
            generate_image_descriptions: Whether to generate descriptions for images
            
        Returns:
            List of processed Document objects
        """
        # Load chunks
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks_data = json.load(f)
        
        self.logger.info(f"Processing {len(chunks_data)} chunks...")
        
        documents = []
        
        for i, chunk in enumerate(chunks_data):
            content = chunk["content"]
            metadata = chunk["metadata"].copy()
            
            # Generate image description if available
            if generate_image_descriptions and metadata.get("has_image"):
                image_path = metadata.get("image_path")
                if image_path:
                    self.logger.info(f"Processing chunk {i+1}/{len(chunks_data)}: generating image description...")
                    
                    # Use warning name as context
                    context = metadata.get("warning_name", "")
                    description = self.generate_image_description(image_path, context)
                    
                    if description:
                        # Store description in metadata
                        metadata["image_description"] = description
                        
                        # Append description to content for better embedding
                        content = f"{content}\n\n[Image Description: {description}]"
            
            # Create Document
            doc = Document(
                page_content=content,
                metadata=metadata,
            )
            documents.append(doc)
        
        self.logger.info(f"Processed {len(documents)} documents")
        return documents
    
    def create_vectorstore(
        self,
        documents: List[Document],
        collection_name: str = "warning_lights",
    ) -> Chroma:
        """
        Create a Chroma vector store from documents.
        
        Args:
            documents: List of Document objects
            collection_name: Name for the Chroma collection
            
        Returns:
            Chroma vector store instance
        """
        self.logger.info(f"Creating vector store with {len(documents)} documents...")
        
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=collection_name,
            persist_directory=str(self.persist_directory),
        )
        
        self.logger.info(f"Vector store created at {self.persist_directory}")
        return self.vectorstore
    
    def load_vectorstore(
        self,
        collection_name: str = "warning_lights",
    ) -> Chroma:
        """
        Load an existing vector store.
        
        Args:
            collection_name: Name of the Chroma collection
            
        Returns:
            Chroma vector store instance
        """
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_directory),
        )
        
        self.logger.info(f"Loaded vector store from {self.persist_directory}")
        return self.vectorstore
    
    def save_processed_chunks(
        self,
        documents: List[Document],
        output_path: str = "data/chunks_with_descriptions.json",
    ):
        """
        Save processed chunks with image descriptions to JSON.
        
        Args:
            documents: List of processed Document objects
            output_path: Output file path
        """
        chunks_data = []
        for doc in documents:
            chunks_data.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
            })
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(chunks_data, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"Saved processed chunks to {output_path}")


def main():
    """Demo embedding functionality"""
    import argparse
    
    logging.basicConfig(level=logging.INFO)
    
    parser = argparse.ArgumentParser(description="Multimodal Embedder")
    parser.add_argument(
        "--chunks",
        type=str,
        default="data/chunks.json",
        help="Path to chunks.json file"
    )
    parser.add_argument(
        "--no-image-descriptions",
        action="store_true",
        help="Skip generating image descriptions"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/chunks_with_descriptions.json",
        help="Output path for processed chunks"
    )
    
    args = parser.parse_args()
    
    # Check API key
    if not os.environ.get("OPENAI_API_KEY"):
        print("\n⚠️  OPENAI_API_KEY environment variable not set!")
        print("   Please set your API key:")
        print("")
        print("   export OPENAI_API_KEY=your_api_key_here")
        return
    
    # Initialize embedder
    embedder = MultimodalEmbedder()
    
    # Process chunks
    print("\n🚀 Processing chunks...")
    documents = embedder.process_chunks(
        args.chunks,
        generate_image_descriptions=not args.no_image_descriptions,
    )
    
    # Save processed chunks
    embedder.save_processed_chunks(documents, args.output)
    
    # Create vector store
    print("\n📦 Creating vector store...")
    vectorstore = embedder.create_vectorstore(documents)
    
    print(f"\n✅ Embedding complete!")
    print(f"   - Documents: {len(documents)}")
    print(f"   - Vector store: data/vectorstore/")
    print(f"   - Processed chunks: {args.output}")


if __name__ == "__main__":
    main()

