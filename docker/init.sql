CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id        bigserial PRIMARY KEY,
    doc_id    text NOT NULL,
    position  int NOT NULL,
    text      text NOT NULL,
    embedding vector(768),
    tsv       tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);
