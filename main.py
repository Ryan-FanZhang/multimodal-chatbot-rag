"""
Multimodal RAG System - Main Entry Point
Complete pipeline: Parse → Chunk → Embed → Retrieve
"""

import os
import logging
from pathlib import Path


def check_openai_key() -> bool:
    """Check if OpenAI API key is set."""
    if not os.environ.get("OPENAI_API_KEY"):
        print("\n⚠️  OPENAI_API_KEY environment variable not set!")
        print("   Please set your API key:")
        print("")
        print("   export OPENAI_API_KEY=your_api_key_here")
        return False
    return True


def demo_parse_pdf():
    """Step 1: Parse PDF files"""
    from src.pdf_parser import PDFParser
    
    print("=" * 50)
    print("🔍 Step 1: PDF Parsing")
    print("=" * 50)
    
    parser = PDFParser()
    pdf_dir = Path("data/pdfs")
    pdf_files = list(pdf_dir.glob("*.pdf"))
    
    if not pdf_files:
        print("\n⚠️  No PDF files found in data/pdfs/")
        return None
    
    print(f"\n📄 Found {len(pdf_files)} PDF file(s)")
    results = parser.parse_directory()
    
    print("\n📊 Parsing Results:")
    for result in results:
        source = Path(result.get("source_file", "unknown")).name
        meta = result["metadata"]
        print(f"   - {meta['page_count']} pages, {meta['image_count']} images")
    
    return results


def demo_chunking():
    """Step 2: Chunk documents"""
    from src.chunker import MultimodalChunker
    
    print("\n" + "=" * 50)
    print("✂️  Step 2: Multimodal Chunking")
    print("=" * 50)
    
    parsed_dir = Path("data/parsed")
    if not parsed_dir.exists() or not list(parsed_dir.rglob("*_content.json")):
        print("\n⚠️  No parsed documents found.")
        return None
    
    chunker = MultimodalChunker()
    documents = chunker.chunk_directory(str(parsed_dir))
    
    print(f"\n✅ Created {len(documents)} chunks")
    chunker.save_chunks(documents, "data/chunks.json")
    
    return documents


def demo_embedding():
    """Step 3: Generate embeddings"""
    from src.embedder import MultimodalEmbedder
    
    print("\n" + "=" * 50)
    print("🧮 Step 3: Embedding (OpenAI)")
    print("=" * 50)
    
    if not check_openai_key():
        return None
    
    chunks_path = Path("data/chunks.json")
    if not chunks_path.exists():
        print("\n⚠️  No chunks.json found. Run chunking first.")
        return None
    
    embedder = MultimodalEmbedder()
    
    print("\n🚀 Processing chunks (generating image descriptions)...")
    print("   This may take a few minutes...")
    
    documents = embedder.process_chunks(str(chunks_path))
    embedder.save_processed_chunks(documents, "data/chunks_with_descriptions.json")
    
    print("\n📦 Creating vector store...")
    vectorstore = embedder.create_vectorstore(documents)
    
    print(f"\n✅ Embedded {len(documents)} documents")
    return vectorstore


def demo_query():
    """Step 4: Interactive query with Hybrid Search"""
    from src.retriever import HybridRetriever
    
    print("\n" + "=" * 50)
    print("💬 Step 4: Query Interface (Hybrid Search)")
    print("=" * 50)
    
    if not check_openai_key():
        return
    
    vectorstore_dir = Path("data/vectorstore")
    if not vectorstore_dir.exists():
        print("\n⚠️  No vector store found. Run embedding first.")
        return
    
    retriever = HybridRetriever()
    
    print("\n🚗 Mercedes-Benz Warning Light Assistant (with HyDE)")
    print("-" * 50)
    print("Commands:")
    print("  - Type your question to search")
    print("  - 'dense' / 'sparse' / 'hybrid' - basic methods")
    print("  - 'hyde' / 'hyde_hybrid' - HyDE-enhanced methods")
    print("  - 'compare' to compare all methods for last query")
    print("  - 'quit' to exit\n")
    
    current_method = "hyde_hybrid"  # Default to best method
    last_query = ""
    
    while True:
        try:
            query = input(f"You [{current_method}]: ").strip()
        except EOFError:
            break
            
        if query.lower() in ["quit", "exit", "q"]:
            print("\nGoodbye! 👋")
            break
        if query.lower() in ["dense", "sparse", "hybrid", "hyde", "hyde_hybrid"]:
            current_method = query.lower()
            print(f"✓ Switched to {current_method} retrieval\n")
            continue
        if query.lower() == "compare" and last_query:
            print("\n⏳ Comparing all methods (HyDE takes a moment)...")
            comparison = retriever.compare_methods(last_query, k=3)
            print("\n📊 Method Comparison:")
            for method, data in comparison["results"].items():
                icon = "🧠" if "hyde" in method else "📊"
                print(f"   {icon} {method}: {[n[:25]+'...' for n in data['docs']]}")
            print()
            continue
        if not query:
            continue
        
        last_query = query
        print("\n🔍 Searching..." + (" (generating hypothetical document...)" if "hyde" in current_method else ""))
        result = retriever.query(query, k=3, method=current_method)
        
        print(f"\n🤖 Assistant: {result['answer']}")
        
        print(f"\n📚 Sources ({current_method}):")
        for source in result["sources"]:
            icon = "🖼️" if source["has_image"] else "📄"
            print(f"   {icon} {source['warning_name']}")
        print()


def run_full_pipeline():
    """Run the complete RAG pipeline"""
    print("\n" + "=" * 60)
    print("🚀 MULTIMODAL RAG SYSTEM - Full Pipeline")
    print("=" * 60)
    
    # Step 1: Parse
    parse_results = demo_parse_pdf()
    if not parse_results:
        return
    
    # Step 2: Chunk
    chunks = demo_chunking()
    if not chunks:
        return
    
    # Step 3: Embed (requires API key)
    if check_openai_key():
        vectorstore = demo_embedding()
        if vectorstore:
            # Step 4: Query
            demo_query()
    else:
        print("\n📊 Pipeline stopped at embedding step (no API key)")
        print("   To continue, set OPENAI_API_KEY and run:")
        print("   python -c 'from main import demo_embedding, demo_query; demo_embedding(); demo_query()'")


def main():
    """Main entry point with menu"""
    import sys
    
    logging.basicConfig(level=logging.WARNING)  # Reduce noise
    
    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == "parse":
            demo_parse_pdf()
        elif cmd == "chunk":
            demo_chunking()
        elif cmd == "embed":
            demo_embedding()
        elif cmd == "query":
            demo_query()
        elif cmd == "all":
            run_full_pipeline()
        else:
            print(f"Unknown command: {cmd}")
            print("Available: parse, chunk, embed, query, all")
    else:
        # Default: run full pipeline
        run_full_pipeline()


if __name__ == "__main__":
    main()
