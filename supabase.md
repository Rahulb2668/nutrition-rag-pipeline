-- 1. Enable the pgvector extension to work with embeddings
create extension if not exists vector;

-- 2. Create the table to store your text chunks and their vectors
create table if not exists public.chunks (
id bigserial primary key,
doc_id text not null,
chunk_index int not null,
content text not null,
metadata jsonb default '{}'::jsonb, -- Using jsonb is better for performance
embedding vector(1536) -- 1536 is the dimension for OpenAI embeddings
);

-- 3. Create an index to make searches faster
create index if not exists idx_chunks_embedding
on public.chunks using ivfflat (embedding vector_cosine_ops)
with (lists = 100);

-- 4. Create the search function (RPC) for your frontend/backend to call
create or replace function public.match_documents(
query_embedding vector(1536),
match_count int default 5,
filter jsonb default '{}'::jsonb
)
returns table (
id bigint,
doc_id text,
chunk_index int,
content text,
metadata jsonb,
similarity float
)
language plpgsql
as $$
begin
  return query
  select
    chunks.id,
    chunks.doc_id,
    chunks.chunk_index,
    chunks.content,
    chunks.metadata,
    1 - (chunks.embedding <=> query_embedding) as similarity
  from chunks
  where chunks.metadata @> filter
  order by chunks.embedding <=> query_embedding
  limit match_count;
end;
$$;
