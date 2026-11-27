import uuid

def process_and_store_pdf(chunks: list[str], source_name: str, client, collection, embedding_model: str):
    # 1. Remove empty or whitespace-only chunks before embedding
    clean_chunks = [c.strip() for c in chunks if c and c.strip()]
    
    if not clean_chunks:
        raise ValueError(f"No readable text extracted from {source_name}.")

    # 2. Generate embeddings in safe batches (max 100 per API call)
    all_embeddings = []
    batch_size = 50
    
    for i in range(0, len(clean_chunks), batch_size):
        batch = clean_chunks[i : i + batch_size]
        response = client.models.embed_content(
            model=embedding_model,
            contents=batch
        )
        # Use extend (not append) so all_embeddings stays a flat list of vectors
        all_embeddings.extend([emb.values for emb in response.embeddings])

    # 3. Verify 1-to-1 alignment before inserting into ChromaDB
    if len(clean_chunks) != len(all_embeddings):
        raise ValueError(
            f"Embedding count ({len(all_embeddings)}) does not match text count ({len(clean_chunks)})."
        )

    # 4. Generate matching IDs and metadata lists of the exact same length
    ids = [f"{source_name}_{uuid.uuid4().hex[:8]}_{i}" for i in range(len(clean_chunks))]
    metadatas = [{"source": source_name, "chunk_index": i} for i in range(len(clean_chunks))]

    collection.add(
        documents=clean_chunks,
        embeddings=all_embeddings,
        metadatas=metadatas,
        ids=ids
    )
