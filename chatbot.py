
import faiss
import pickle
import numpy as np
from ingest import embed_docs, normalize, client, CHAT_MODEL   # reuse your embedding function

# Load FAISS index
# De-serialize from binary to FAISS index object
index = faiss.read_index("faiss_index.bin")

# Load metadata dictionaries.
#De-serializes from pickle to python dictionaries.
with open("id_to_text.pkl", "rb") as f:
    id_to_text = pickle.load(f)

with open("id_to_metadata.pkl", "rb") as f:
    id_to_metadata = pickle.load(f)


def retrieve(queries,index,id_to_text,id_to_metadata, top_k=3):
    """Performs a cosine similarity search using FAISS.
    Args:
    Queries : A single user query or a list of queries.
    index (IndexFlatIP): faiss index with stored normalized vectors of document chunks.
    id_to_text (dict): Mapping from FAISS id to document chunks.
    id_to_metadata(dict): Mapping from FAISS id to metadata.
    
    returns:
    results : a list of tuples of distance and chunk_text.
    context_chunks: List of retrieved chunk texts to be used as context.
    context_metadata : List of retrieved metadata to be used for source citation.    

    """
    #Enforcing a list for the queries pipeline.
    if isinstance(queries,str):
        queries = [queries]
        
    #Transform query into embeddings
    #query_vector = embed_model.embed_query(query)
    query_vector = embed_docs(queries)
    
    #converts embeddings to numpy array. Required by Faiss
    query_np = np.array(query_vector).astype("float32")

    #normalize the query
    query_normalized = normalize(query_np)

    #performs similarity search on the FAISS index
    distances, indices = index.search(query_normalized, top_k)

    results = []
    context_chunks = []
    context_metadata = []

    #Map FAISS Id's to text and metadata
    for dist, idx in zip(distances[0],indices[0]):
        chunk_text = id_to_text.get(idx, "")
        chunk_metadata = id_to_metadata.get(idx, {})
        results.append((dist, chunk_text))
        context_chunks.append(chunk_text)
        context_metadata.append(chunk_metadata)    
   
    return results, context_chunks, context_metadata 

conversation_history = []

def conversation_manager(query, answer=None):
    global conversation_history
    if answer:
        # store both user query and assistant answer
        conversation_history.append({"role": "user", "content": query})
        conversation_history.append({"role": "assistant", "content": answer})
    # return last N turns for context
    return conversation_history[-5:]  # sliding window

def generate_answer(query, context_chunks, context_metadata,history):
    """
    Generate an answer using the retrieved context.
    - context_chunks
    - context_metadata

    Args:
        query (str): The user’s question.
        context_chunks (list): List of text chunks retrieved from FAISS.
        context_metadata (list): List of metadata dicts aligned with context_chunks.

    Returns:
        str: An LLM response that uses context and cites sources.
    """

    # Build context string for the model
    context_text = "\n".join(
        [f"Chunk {i+1}: {chunk}" for i, chunk in enumerate(context_chunks)]
    )

    # Optionally build provenance notes
    provenance = "\n".join(
        [f"Chunk {i+1} metadata: {meta}" for i, meta in enumerate(context_metadata)]
    )

    # Construct the prompt for your LLM
    prompt = f"""
    Query: {query}

    Context:
    {context_text}

    Provenance:
    {provenance}

    Answer:
    """

    # TBD
    answer = client.chat.completions.create(
    model=CHAT_MODEL,
    messages= history + [
        {"role": "system", "content": (
            "You area helpful investment assistant. Anchor your responses to the context"
            "provided. If answer un-available in the context, respond exactly with"
            "'I don't have enough information in provided document'."
            "Where possible include the source information from Provenance in your answer."
            "Ensure answers are to the point and not more than 2-3 lines."
        ) },
        {"role": "user", "content": prompt}
    ]
)
    return answer.choices[0].message.content

# Metadata formatter to produce clean, readable source citations
def format_provenance(metadata_list):
    """
    Formats metadata into human readable strings.

    Args:
    metadata_list : Raw metadata
    returns : formatted strings
    """
    provenance_formatted = []
    for m in metadata_list:
        file_name = m.get("source", "").split("/")[-1]
        page = m.get("page", "N/A")
        page_label = m.get("page_label", "N/A")
        provenance_formatted.append(f"{file_name}, page {page} (page label {page_label})")
    return provenance_formatted

def rag_pipeline(query):
    """
    The pipeline take a user query and provides a context-aware response.
    Orchestrates retrieval and generation.

    Arg:
    query (str) - A user query provided at the chat prompt.
    returns: A dictionary containing a LLM generated response and provenance (source document citation).
    """
    #The RAG pipeline
    
    #Retrieve context relevant information

    results, context_chunks, context_metadata = retrieve(query,index, id_to_text, id_to_metadata)

    #Maintain conversation history.
    history = conversation_manager(query)

    #Answer with context and conversation history. 
    answer = generate_answer(query,context_chunks, context_metadata,history)

    #Update history with new turn
    conversation_manager(query,answer)

    # Formatted (human readable) source citation
    citation = format_provenance(context_metadata)
    
    # LLM's natural language response along with citation.
    return {
        "answer": answer,
        "citation": citation
    }

if __name__=="__main__":
   queries = [
       "What is Net Asset Value (NAV) of a mutual fund scheme and how is it calculated?",
       "How often is NAV determined and disclosed for mutual fund schemes?",
       "What is the Fund Type of ICICI Prudential Balanced Hybrid Fund?",
       "Tell me about yoga postures?"
   ]

   for query in queries:
        response = rag_pipeline(query)

        print("\nUser: ", query)
        print("Assistant:",response["answer"])
        print("Assistant: ", response["citation"])

        #update history
        conversation_manager(query, response["answer"])

   
   
   
 
