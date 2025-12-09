"""
Multimodal Retriever Module with Hybrid Search and HyDE
Combines dense (vector) and sparse (BM25) retrieval for better results.
Supports HyDE (Hypothetical Document Embeddings) for query rewriting.
"""

import os
import base64
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from openai import OpenAI

# Try different import paths for EnsembleRetriever
try:
    from langchain.retrievers.ensemble import EnsembleRetriever
except ImportError:
    try:
        from langchain.retrievers import EnsembleRetriever
    except ImportError:
        # Fallback: implement simple ensemble
        EnsembleRetriever = None


class HybridRetriever:
    """
    Hybrid retriever combining dense (vector) and sparse (BM25) search.
    Uses Reciprocal Rank Fusion (RRF) to combine results.
    """
    
    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        embedding_model: str = "text-embedding-ada-002",
        chat_model: str = "gpt-4o-mini",
        persist_directory: str = "data/vectorstore",
        collection_name: str = "warning_lights",
        chunks_path: str = "data/chunks.json",
        dense_weight: float = 0.5,
        sparse_weight: float = 0.5,
    ):
        """
        Initialize the hybrid retriever.
        
        Args:
            openai_api_key: OpenAI API key
            embedding_model: Model for query embedding
            chat_model: Model for answer generation
            persist_directory: Vector store directory
            collection_name: Chroma collection name
            chunks_path: Path to chunks.json for BM25
            dense_weight: Weight for dense (vector) retrieval
            sparse_weight: Weight for sparse (BM25) retrieval
        """
        self.logger = logging.getLogger("HybridRetriever")
        
        # Get API key
        self.api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not found.")
        
        # Initialize OpenAI client
        self.openai_client = OpenAI(api_key=self.api_key)
        self.chat_model = chat_model
        
        # Check if vision is supported
        self.supports_vision = any(x in chat_model.lower() for x in ["gpt-4o", "gpt-4-turbo", "gpt-4-vision"])
        
        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            model=embedding_model,
            openai_api_key=self.api_key,
        )
        
        # Load vector store (Dense Retriever)
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=persist_directory,
        )
        self.dense_retriever = self.vectorstore.as_retriever(search_kwargs={"k": 10})
        
        # Initialize BM25 (Sparse Retriever)
        self.bm25_retriever = self._init_bm25(chunks_path)
        
        # Create Ensemble Retriever (if available)
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        
        if EnsembleRetriever is not None:
            self.ensemble_retriever = EnsembleRetriever(
                retrievers=[self.dense_retriever, self.bm25_retriever],
                weights=[dense_weight, sparse_weight],
            )
            self.use_ensemble = True
        else:
            self.ensemble_retriever = None
            self.use_ensemble = False
            self.logger.warning("EnsembleRetriever not available, using manual fusion")
        
        self.logger.info(f"Hybrid retriever initialized (dense={dense_weight}, sparse={sparse_weight})")
    
    def _init_bm25(self, chunks_path: str) -> BM25Retriever:
        """
        Initialize BM25 retriever from chunks.
        
        Args:
            chunks_path: Path to chunks.json file
            
        Returns:
            BM25Retriever instance
        """
        import json
        
        # Load chunks
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks_data = json.load(f)
        
        # Convert to Documents
        documents = []
        for chunk in chunks_data:
            doc = Document(
                page_content=chunk["content"],
                metadata=chunk["metadata"],
            )
            documents.append(doc)
        
        # Create BM25 retriever
        bm25_retriever = BM25Retriever.from_documents(documents)
        bm25_retriever.k = 10  # Retrieve top 10 for fusion
        
        self.logger.info(f"BM25 retriever initialized with {len(documents)} documents")
        return bm25_retriever
    
    def _encode_image_to_base64(self, image_path: str) -> Optional[str]:
        """Encode image to base64."""
        path = Path(image_path)
        if not path.exists():
            return None
        with open(path, "rb") as f:
            return base64.standard_b64encode(f.read()).decode("utf-8")
    
    def _get_image_media_type(self, image_path: str) -> str:
        """Get media type from file extension."""
        ext = Path(image_path).suffix.lower()
        media_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        return media_types.get(ext, "image/png")
    
    def retrieve_dense(self, query: str, k: int = 5) -> List[Document]:
        """
        Dense retrieval only (vector similarity).
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of Documents
        """
        docs = self.vectorstore.similarity_search(query, k=k)
        return docs
    
    def retrieve_sparse(self, query: str, k: int = 5) -> List[Document]:
        """
        Sparse retrieval only (BM25 keyword matching).
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of Documents
        """
        self.bm25_retriever.k = k
        docs = self.bm25_retriever.invoke(query)
        return docs
    
    # ==================== HyDE Methods ====================
    
    def generate_hypothetical_document(self, query: str) -> str:
        """
        Generate a hypothetical document (answer) for HyDE.
        
        The idea is to generate what an ideal answer would look like,
        then use that for retrieval instead of the original query.
        
        Args:
            query: User's original question
            
        Returns:
            Hypothetical document/answer
        """
        hyde_prompt = f"""You are a Mercedes-Benz technical expert. 
Given the following question about dashboard warning lights, write a detailed technical answer 
as if you were writing documentation about this warning light.

Question: {query}

Write a comprehensive answer that includes:
1. What the warning light looks like
2. What it means
3. What causes it to appear
4. What action the driver should take
5. Safety recommendations

Write in a professional, informative tone. This will be used to search a knowledge base."""

        try:
            response = self.openai_client.chat.completions.create(
                model=self.chat_model,
                messages=[
                    {"role": "system", "content": "You are a Mercedes-Benz technical documentation writer."},
                    {"role": "user", "content": hyde_prompt}
                ],
                max_tokens=300,
                temperature=0.7,  # Some creativity for diverse hypothetical docs
            )
            
            hypothetical_doc = response.choices[0].message.content
            self.logger.info(f"Generated HyDE document ({len(hypothetical_doc)} chars)")
            return hypothetical_doc
            
        except Exception as e:
            self.logger.error(f"Failed to generate hypothetical document: {e}")
            return query  # Fallback to original query
    
    def retrieve_hyde(self, query: str, k: int = 5) -> List[Document]:
        """
        HyDE retrieval: generate hypothetical document, then search.
        
        Args:
            query: User's original question
            k: Number of results
            
        Returns:
            List of Documents
        """
        # Step 1: Generate hypothetical document
        hypothetical_doc = self.generate_hypothetical_document(query)
        
        # Step 2: Use hypothetical doc for dense retrieval
        docs = self.vectorstore.similarity_search(hypothetical_doc, k=k)
        
        self.logger.info(f"HyDE retrieval returned {len(docs)} documents")
        return docs
    
    def retrieve_hyde_hybrid(self, query: str, k: int = 5) -> List[Document]:
        """
        Combined HyDE + Hybrid retrieval.
        - HyDE for dense retrieval (semantic)
        - Original query for sparse retrieval (keyword)
        - RRF fusion of results
        
        Args:
            query: User's original question
            k: Number of results
            
        Returns:
            List of Documents
        """
        # Step 1: Generate hypothetical document
        hypothetical_doc = self.generate_hypothetical_document(query)
        
        # Step 2: Dense retrieval with hypothetical doc
        hyde_docs = self.vectorstore.similarity_search(hypothetical_doc, k=k*2)
        
        # Step 3: Sparse retrieval with original query (keywords matter)
        sparse_docs = self.retrieve_sparse(query, k=k*2)
        
        # Step 4: RRF fusion
        doc_scores = {}
        
        for rank, doc in enumerate(hyde_docs):
            content_hash = hash(doc.page_content[:200])
            rrf_score = self.dense_weight / (rank + 60)
            if content_hash in doc_scores:
                doc_scores[content_hash] = (doc, doc_scores[content_hash][1] + rrf_score)
            else:
                doc_scores[content_hash] = (doc, rrf_score)
        
        for rank, doc in enumerate(sparse_docs):
            content_hash = hash(doc.page_content[:200])
            rrf_score = self.sparse_weight / (rank + 60)
            if content_hash in doc_scores:
                doc_scores[content_hash] = (doc, doc_scores[content_hash][1] + rrf_score)
            else:
                doc_scores[content_hash] = (doc, rrf_score)
        
        # Sort and return top k
        sorted_docs = sorted(doc_scores.values(), key=lambda x: x[1], reverse=True)
        result_docs = [doc for doc, score in sorted_docs[:k]]
        
        self.logger.info(f"HyDE+Hybrid retrieval returned {len(result_docs)} documents")
        return result_docs
    
    # ==================== End HyDE Methods ====================
    
    def retrieve_hybrid(self, query: str, k: int = 5) -> List[Document]:
        """
        Hybrid retrieval combining dense and sparse.
        Uses Reciprocal Rank Fusion (RRF) when EnsembleRetriever is not available.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of Documents (deduplicated and ranked)
        """
        if self.use_ensemble and self.ensemble_retriever:
            # Use LangChain's EnsembleRetriever
            docs = self.ensemble_retriever.invoke(query)
        else:
            # Manual RRF fusion
            docs = self._manual_rrf_fusion(query, k * 2)
        
        # Deduplicate by content
        seen_content = set()
        unique_docs = []
        for doc in docs:
            content_hash = hash(doc.page_content[:200])
            if content_hash not in seen_content:
                seen_content.add(content_hash)
                unique_docs.append(doc)
            if len(unique_docs) >= k:
                break
        
        self.logger.info(f"Hybrid search returned {len(unique_docs)} unique documents")
        return unique_docs
    
    def _manual_rrf_fusion(self, query: str, k: int = 10) -> List[Document]:
        """
        Manual Reciprocal Rank Fusion for combining dense and sparse results.
        
        RRF Score = sum(1 / (rank + 60)) for each retriever
        
        Args:
            query: Search query
            k: Number of results to fetch from each retriever
            
        Returns:
            Fused and ranked documents
        """
        # Get results from both retrievers
        dense_docs = self.retrieve_dense(query, k)
        sparse_docs = self.retrieve_sparse(query, k)
        
        # Calculate RRF scores
        doc_scores = {}  # content_hash -> (doc, score)
        
        # Dense results
        for rank, doc in enumerate(dense_docs):
            content_hash = hash(doc.page_content[:200])
            rrf_score = self.dense_weight / (rank + 60)
            if content_hash in doc_scores:
                doc_scores[content_hash] = (doc, doc_scores[content_hash][1] + rrf_score)
            else:
                doc_scores[content_hash] = (doc, rrf_score)
        
        # Sparse results
        for rank, doc in enumerate(sparse_docs):
            content_hash = hash(doc.page_content[:200])
            rrf_score = self.sparse_weight / (rank + 60)
            if content_hash in doc_scores:
                doc_scores[content_hash] = (doc, doc_scores[content_hash][1] + rrf_score)
            else:
                doc_scores[content_hash] = (doc, rrf_score)
        
        # Sort by score and return documents
        sorted_docs = sorted(doc_scores.values(), key=lambda x: x[1], reverse=True)
        return [doc for doc, score in sorted_docs]
    
    def retrieve_with_scores(
        self,
        query: str,
        k: int = 5,
        method: str = "hybrid"
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve with relevance scores.
        
        Args:
            query: Search query
            k: Number of results
            method: "dense", "sparse", or "hybrid"
            
        Returns:
            List of (Document, score) tuples
        """
        if method == "dense":
            results = self.vectorstore.similarity_search_with_score(query, k=k)
            # Lower score is better in Chroma, invert for consistency
            return [(doc, 1 / (1 + score)) for doc, score in results]
        elif method == "sparse":
            docs = self.retrieve_sparse(query, k)
            # BM25 doesn't return scores via LangChain, assign descending scores
            return [(doc, 1.0 - i * 0.1) for i, doc in enumerate(docs)]
        else:
            docs = self.retrieve_hybrid(query, k)
            # Ensemble doesn't return scores, assign by position
            return [(doc, 1.0 - i * 0.1) for i, doc in enumerate(docs)]
    
    def generate_answer(
        self,
        query: str,
        retrieved_docs: List[Document],
        include_images: bool = True,
    ) -> str:
        """
        Generate an answer using LLM with retrieved context.
        
        Args:
            query: User's question
            retrieved_docs: Retrieved relevant documents
            include_images: Whether to include images in the prompt
            
        Returns:
            Generated answer
        """
        # Build context from retrieved documents
        context_parts = []
        images_to_include = []
        
        for i, doc in enumerate(retrieved_docs):
            context_parts.append(f"[Document {i+1}]")
            context_parts.append(doc.page_content)
            
            # Collect images if available and model supports vision
            if include_images and self.supports_vision and doc.metadata.get("has_image"):
                image_path = doc.metadata.get("image_path")
                if image_path and Path(image_path).exists():
                    images_to_include.append({
                        "path": image_path,
                        "name": doc.metadata.get("warning_name", f"Image {i+1}"),
                    })
            
            context_parts.append("")
        
        context = "\n".join(context_parts)
        
        # Build messages
        system_prompt = """You are a helpful Mercedes-Benz service assistant. 
Answer questions about dashboard warning lights based on the provided context and images.
Be concise but informative. If the context doesn't contain relevant information, say so.
Always mention safety recommendations when discussing warning lights."""
        
        # Build user content
        if self.supports_vision and images_to_include:
            # Multimodal message
            user_content = [
                {
                    "type": "text",
                    "text": f"""Question: {query}

Context from knowledge base:
{context}

Please answer the question based on the context above."""
                }
            ]
            
            # Add images
            for img_info in images_to_include[:3]:  # Limit to 3 images
                image_base64 = self._encode_image_to_base64(img_info["path"])
                if image_base64:
                    media_type = self._get_image_media_type(img_info["path"])
                    user_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{image_base64}",
                            "detail": "low",
                        }
                    })
        else:
            # Text-only message
            user_content = f"""Question: {query}

Context from knowledge base:
{context}

Please answer the question based on the context above."""
        
        try:
            response = self.openai_client.chat.completions.create(
                model=self.chat_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                max_tokens=500,
            )
            
            answer = response.choices[0].message.content
            return answer
            
        except Exception as e:
            self.logger.error(f"Failed to generate answer: {e}")
            return f"Error generating answer: {e}"
    
    def query(
        self,
        question: str,
        k: int = 3,
        method: str = "hybrid",
        include_images: bool = True,
        use_hyde: bool = False,
    ) -> Dict[str, Any]:
        """
        Full RAG pipeline: retrieve + generate.
        
        Args:
            question: User's question
            k: Number of documents to retrieve
            method: "dense", "sparse", "hybrid", "hyde", or "hyde_hybrid"
            include_images: Whether to include images in generation
            use_hyde: Enable HyDE for any method (deprecated, use method="hyde")
            
        Returns:
            Dict with answer, sources, and metadata
        """
        # Retrieve based on method
        if method == "hyde":
            docs = self.retrieve_hyde(question, k=k)
        elif method == "hyde_hybrid":
            docs = self.retrieve_hyde_hybrid(question, k=k)
        elif use_hyde:
            # Legacy support: use_hyde flag
            docs = self.retrieve_hyde(question, k=k)
            method = "hyde"
        elif method == "dense":
            docs = self.retrieve_dense(question, k=k)
        elif method == "sparse":
            docs = self.retrieve_sparse(question, k=k)
        else:
            docs = self.retrieve_hybrid(question, k=k)
        
        # Generate answer
        answer = self.generate_answer(question, docs, include_images)
        
        # Build response
        sources = []
        for doc in docs:
            sources.append({
                "warning_name": doc.metadata.get("warning_name", "Unknown"),
                "has_image": doc.metadata.get("has_image", False),
                "image_path": doc.metadata.get("image_path"),
                "content_preview": doc.page_content[:200] + "...",
            })
        
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "num_sources": len(sources),
            "retrieval_method": method,
        }
    
    def compare_methods(
        self,
        question: str,
        k: int = 3,
        include_hyde: bool = True,
    ) -> Dict[str, Any]:
        """
        Compare different retrieval methods including HyDE.
        
        Args:
            question: User's question
            k: Number of documents to retrieve
            include_hyde: Whether to include HyDE methods (slower)
            
        Returns:
            Dict with results from each method
        """
        results = {}
        
        # Base methods
        methods = ["dense", "sparse", "hybrid"]
        if include_hyde:
            methods.extend(["hyde", "hyde_hybrid"])
        
        for method in methods:
            if method == "dense":
                docs = self.retrieve_dense(question, k)
            elif method == "sparse":
                docs = self.retrieve_sparse(question, k)
            elif method == "hybrid":
                docs = self.retrieve_hybrid(question, k)
            elif method == "hyde":
                docs = self.retrieve_hyde(question, k)
            elif method == "hyde_hybrid":
                docs = self.retrieve_hyde_hybrid(question, k)
            else:
                continue
            
            results[method] = {
                "docs": [doc.metadata.get("warning_name", "Unknown") for doc in docs],
                "count": len(docs),
            }
        
        return {
            "question": question,
            "results": results,
        }


# Keep backward compatibility
class MultimodalRetriever(HybridRetriever):
    """Alias for HybridRetriever for backward compatibility."""
    pass


def main():
    """Demo retrieval functionality"""
    import argparse
    
    logging.basicConfig(level=logging.INFO)
    
    parser = argparse.ArgumentParser(description="Hybrid Retriever")
    parser.add_argument(
        "--query",
        type=str,
        help="Text query to search"
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["dense", "sparse", "hybrid"],
        default="hybrid",
        help="Retrieval method"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare all retrieval methods"
    )
    parser.add_argument(
        "-k",
        type=int,
        default=3,
        help="Number of documents to retrieve"
    )
    
    args = parser.parse_args()
    
    # Check API key
    if not os.environ.get("OPENAI_API_KEY"):
        print("\n⚠️  OPENAI_API_KEY environment variable not set!")
        return
    
    # Initialize retriever
    print("\n🔧 Initializing Hybrid Retriever...")
    retriever = HybridRetriever()
    
    if args.query:
        if args.compare:
            # Compare all methods
            print(f"\n🔍 Comparing methods for: {args.query}")
            comparison = retriever.compare_methods(args.query, k=args.k)
            
            print("\n" + "=" * 60)
            for method, data in comparison["results"].items():
                print(f"\n📊 {method.upper()} ({data['count']} results):")
                for i, name in enumerate(data["docs"]):
                    print(f"   {i+1}. {name}")
        else:
            # Single method query
            print(f"\n🔍 Query ({args.method}): {args.query}")
            result = retriever.query(args.query, k=args.k, method=args.method)
            
            print("\n" + "=" * 60)
            print("📝 Answer:")
            print("=" * 60)
            print(result["answer"])
            
            print(f"\n📚 Sources ({result['retrieval_method']}):")
            for i, source in enumerate(result["sources"]):
                icon = "🖼️" if source["has_image"] else "📄"
                print(f"   {icon} {source['warning_name']}")
    else:
        # Interactive mode
        print("\n🚗 Mercedes-Benz Warning Light Assistant (Hybrid Search)")
        print("=" * 60)
        print("Commands:")
        print("  - Type your question to search")
        print("  - 'dense' / 'sparse' / 'hybrid' to switch method")
        print("  - 'compare <question>' to compare all methods")
        print("  - 'quit' to exit")
        print()
        
        current_method = "hybrid"
        
        while True:
            try:
                query = input(f"You [{current_method}]: ").strip()
            except EOFError:
                break
            
            if query.lower() in ["quit", "exit", "q"]:
                print("\nGoodbye! 👋")
                break
            if query.lower() in ["dense", "sparse", "hybrid"]:
                current_method = query.lower()
                print(f"Switched to {current_method} retrieval\n")
                continue
            if query.lower().startswith("compare "):
                q = query[8:]
                comparison = retriever.compare_methods(q, k=args.k)
                print("\n" + "-" * 40)
                for method, data in comparison["results"].items():
                    print(f"{method}: {data['docs']}")
                print("-" * 40 + "\n")
                continue
            if not query:
                continue
            
            result = retriever.query(query, k=args.k, method=current_method)
            print(f"\n🤖 Assistant: {result['answer']}")
            print(f"   (Sources: {', '.join([s['warning_name'][:30] for s in result['sources'][:2]])}...)\n")


if __name__ == "__main__":
    main()
