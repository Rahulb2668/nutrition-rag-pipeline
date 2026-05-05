import fitz
from tqdm.auto import tqdm
from spacy.lang.en import English
import re
import os
from openai import OpenAI
import pandas as pd
from dotenv import load_dotenv
from supabase import create_client, Client
import uuid
import json

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
supabase_client = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SECRET_KEY"))

nlp = English()
nlp.add_pipe("sentencizer")


PDF_PATH  = "human_nutrition_2020.pdf"
SENTENCE_CHUNK_SIZE = 10
CSV_PATH = "text_chunks_and_embeddings.csv"


def text_formatter(text: str) -> str:
    """Performs minor formatting on text extracted from PDFs."""
    cleaned_text = text.replace("\n", " ").strip()  
    return cleaned_text

def open_and_read(pdf_path):
    docs = fitz.open(pdf_path)

    pages_and_texts =[]

    for page_number , page in tqdm(enumerate(docs)):
        text = page.get_text()
        text = text_formatter(text)

        pages_and_texts.append({        
        "page_number": page_number - 41,
        "character_count": len(text),
        "word_count": len(text.split()),
        "sentence_count": len(text.split(". ")),
        "token_count": len(text)/4,
        "text": text
        })

    return pages_and_texts


def save_to_csv(chunks, fileName = CSV_PATH):
    """
    Saves the given list of chunks to a CSV file.
    """
    df = pd.DataFrame(chunks)
    df["embedding"] = df["embedding"].apply(lambda x: json.dumps(x))
    df.to_csv(fileName, index=False)
    print(f"Saved {len(chunks)} chunks to {fileName}")


def load_from_csv(fileName = CSV_PATH):
    if not os.path.exists(fileName):
        return None
    df = pd.read_csv(fileName)
    df["embedding"] = df["embedding"].apply(lambda x: json.loads(x))
    return df.to_dict("records")

def split_list(input_list: list, slice_size: int):
    return [input_list[i:i+slice_size] for i in range(0, len(input_list), slice_size)]

def sentencizer_pdf(pages_and_texts: list):
    for item in tqdm(pages_and_texts, desc="Sentencizing"):
        doc = nlp(item['text'])
        item['sentences'] = [str(sent) for sent in doc.sents]
        item['page_sentence_count_spacy'] = len(item['sentences'])


def sentence_chunking(pages_and_texts: list, chunk_size: int = 10):
    for item in tqdm(pages_and_texts, desc="Creating sentence chunks"):
        item["sentence_chunks"] = split_list(item["sentences"], slice_size=chunk_size)
        item["num_chunks"] = len(item["sentence_chunks"])


def chunk_pdf(pages_and_texts: list, chunk_size: int = 10):
    sentencizer_pdf(pages_and_texts)
    sentence_chunking(pages_and_texts, chunk_size=chunk_size)

    pages_and_chunks = []
    global_chunk_index = 0

    for item in tqdm(pages_and_texts, desc="Creating final chunks"):
        for chunk_idx, sentence_chunk in enumerate(item["sentence_chunks"]):
            joined_text = " ".join(sentence_chunk).strip()
            joined_text = re.sub(r'\.([A-Z])', r'. \1', joined_text)
            joined_text = " ".join(joined_text.split())  # normalize spaces

            chunk_dict = {
                "page_number": item["page_number"],
                "chunk_text": joined_text,
                "chunk_word_count": len(joined_text.split()),
                "chunk_token_count": len(joined_text) / 4,
                "chunk_index": global_chunk_index, 
                "chunk_index_per_page": chunk_idx
            }
            pages_and_chunks.append(chunk_dict)
            global_chunk_index += 1

    return pages_and_chunks


def filter_chunk_min_token_length(pages_and_chunks, min_token_length=30):
    filtered_pages_and_chunks = [chunk for chunk in pages_and_chunks if chunk["chunk_token_count"] >= min_token_length]

    print(f"Chunked from {len(pages_and_chunks)} to {len(filtered_pages_and_chunks)} chunks.")
    return filtered_pages_and_chunks


def create_embedding(pages_and_chunks, batch_size = 32):
    """
    Creates embeddings for each chunk of text in the given list of dictionaries.
    Each dictionary must contain the key 'chunk_text'.
    """
    text_batches = [chunk["chunk_text"] for chunk in pages_and_chunks]

    all_embeddings = []

    for i in  tqdm(range(0, len(text_batches),batch_size )):
        batch = text_batches[i:i+batch_size]
        response = client.embeddings.create(model="text-embedding-3-small", input=batch)
        embedding_batch = [item.embedding for item in response.data]
        all_embeddings.extend(embedding_batch)

    for i, chunk in enumerate(pages_and_chunks):
        chunk["embedding"] = all_embeddings[i]
    return pages_and_chunks

def create_or_load_embeddings(pages_and_chunks, batch_size=100):
    cached_chunks = load_from_csv()
    if cached_chunks is not None:
        return cached_chunks

    chunks_with_embeddings = create_embedding(pages_and_chunks, batch_size=batch_size)

    save_to_csv(chunks_with_embeddings)
    
    return chunks_with_embeddings


def prepare_data_for_supabase(pages_and_chunks):
    for chunk in pages_and_chunks:
        chunk['doc_id'] = str(uuid.uuid4())
        chunk['content'] = chunk['chunk_text']
        chunk["metadata"] = {
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"],
            "chunk_index_per_page": chunk["chunk_index_per_page"],
            "source": "human-nutrition-text.pdf"
        }
    return pages_and_chunks


def insert_to_supabase(chunks, batch_size=100):
    """
    Insert chunks into Supabase `chunks` table
    """
    print(f"Inserting {len(chunks)} chunks to Supabase...")

    for i in tqdm(range(0, len(chunks), batch_size)):
        batch = chunks[i:i + batch_size]
        
        data_to_insert = []
        
        for chunk in batch:
            data_to_insert.append({
                "doc_id": "human_nutrition_2020",
                "chunk_index": chunk.get("chunk_index", 0),
                "content": chunk["content"],
                "metadata": chunk["metadata"],
                "embedding": chunk["embedding"]
            })
        
        try:
            response = supabase_client.table("chunks").insert(data_to_insert).execute()
        except Exception as e:
            print(f"Error: {e}")
    print("All chunks inserted successfully!")



def main():
    pages_and_texts = open_and_read(PDF_PATH)
    pages_and_chunks = chunk_pdf(pages_and_texts=pages_and_texts)
    filtered_pages_and_chunks = filter_chunk_min_token_length(pages_and_chunks)
    print(f"Successfully chunked {len(filtered_pages_and_chunks)} chunks.")

    pages_and_chunks_with_embeddings = create_or_load_embeddings(filtered_pages_and_chunks, batch_size=32)
    prepared_chunks = prepare_data_for_supabase(pages_and_chunks_with_embeddings)

    insert_to_supabase(chunks = prepared_chunks, batch_size=80)

    print("Done!")


if __name__ == "__main__":
    main()