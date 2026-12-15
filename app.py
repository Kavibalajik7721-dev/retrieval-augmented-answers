import os
from dataclasses import dataclass
from openai import OpenAI

@dataclass
class Chunk:
    source: str
    chunk_id: int
    text: str

def load_documents(folder="documents"):
    out=[]
    for name in sorted(os.listdir(folder)):
        if name.lower().endswith((".txt",".md")):
            with open(os.path.join(folder,name),encoding="utf-8") as f:
                out.append((name,f.read()))
    return out

def chunk_text(text,size=500,overlap=100):
    words=text.split(); chunks=[]; start=0
    while start<len(words):
        end=min(start+size,len(words)); chunks.append(" ".join(words[start:end]))
        if end==len(words): break
        start=end-overlap
    return chunks

def build_chunks(docs):
    return [Chunk(name,i,piece) for name,text in docs for i,piece in enumerate(chunk_text(text))]

def cosine(a,b):
    dot=sum(x*y for x,y in zip(a,b))
    na=sum(x*x for x in a)**0.5; nb=sum(y*y for y in b)**0.5
    return dot/(na*nb) if na and nb else 0.0

def embed(client,texts):
    r=client.embeddings.create(model=os.getenv("EMBEDDING_MODEL","text-embedding-3-small"),input=texts)
    return [x.embedding for x in r.data]

def retrieve(client,chunks,question,top_k=3):
    vecs=embed(client,[question]+[c.text for c in chunks])
    scored=[(c,cosine(vecs[0],v)) for c,v in zip(chunks,vecs[1:])]
    return sorted(scored,key=lambda x:x[1],reverse=True)[:top_k]

def answer(client,question,retrieved,threshold=.30):
    usable=[x for x in retrieved if x[1]>=threshold]
    if not usable: return "Not in the documents.",[]
    context="\n\n".join(f"[{c.source} | chunk {c.chunk_id}]\n{c.text}" for c,_ in usable)
    r=client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL","gpt-4o-mini"),temperature=0,
        messages=[
            {"role":"system","content":"Answer ONLY from the supplied document passages. If they do not contain enough information, reply exactly: Not in the documents. Do not use outside knowledge."},
            {"role":"user","content":f"DOCUMENT PASSAGES:\n{context}\n\nQUESTION: {question}"}
        ])
    text=r.choices[0].message.content or "Not in the documents."
    sources=[(c.source,c.chunk_id,c.text,s) for c,s in usable]
    return text,sources

def main():
    if not os.getenv("OPENAI_API_KEY"): raise SystemExit("Set OPENAI_API_KEY before running.")
    docs=load_documents()
    if not docs: raise SystemExit("Put .txt or .md files inside documents/.")
    client=OpenAI(); chunks=build_chunks(docs)
    print(f"Loaded {len(docs)} document(s) and {len(chunks)} chunk(s).")
    q=input("Ask a question: ").strip()
    ans,sources=answer(client,q,retrieve(client,chunks,q))
    print("\nAnswer:\n"+ans)
    if sources:
        print("\nRetrieved passages:")
        for src,cid,text,score in sources:
            print(f"\n[{src} | chunk {cid} | similarity {score:.3f}]\n{text}")

if __name__=="__main__": main()
