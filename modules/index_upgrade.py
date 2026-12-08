"""Refresh saved entity annotations without deleting original documents or files."""
from modules.database import get_connection
from modules.ner import NER_VERSION, recognize_entities, extract_entity_records


def refresh_index(df,nlp,matcher,include_journals=True,progress_callback=None):
    with get_connection() as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS entity_index_versions (
            document_id TEXT PRIMARY KEY REFERENCES documents(document_id) ON DELETE CASCADE,
            version TEXT NOT NULL)''')
        fresh={r[0] for r in conn.execute('SELECT document_id FROM entity_index_versions WHERE version=?',(NER_VERSION,))}
        existing_articles=conn.execute('''SELECT document_id,content FROM documents
            WHERE document_type='Article' AND document_id NOT IN
            (SELECT document_id FROM entity_index_versions WHERE version=?)''',(NER_VERSION,)).fetchall()
    pending=[]
    if include_journals:
        for r in df[['Document_ID','Title','Document_Text','Publisher','Country']].itertuples(index=False,name=None):
            if r[0] not in fresh: pending.append(('Journal',r))
    for document_id,content in existing_articles: pending.append(('Article',(document_id,content)))
    total=len(pending); processed=0; errors=[]
    for offset in range(0,total,250):
        batch=pending[offset:offset+250]; ready=[]
        for kind,row in batch:
            did=row[0]; text=row[2] if kind=='Journal' else row[1]
            try:
                doc=recognize_entities(nlp,matcher,text,document_kind=kind)
                records=extract_entity_records(doc,did)
                ready.append((kind,row,records))
            except Exception as exc:
                errors.append({'Document_ID':did,'Error':str(exc)})
        # Commit completed batches atomically; original file BLOBs are never touched.
        with get_connection() as conn:
            for kind,row,records in ready:
                did=row[0]
                if kind=='Journal':
                    conn.execute('''INSERT INTO documents(document_id,title,document_type,content,publisher,country)
                        VALUES(?,?,'Journal',?,?,?) ON CONFLICT(document_id) DO UPDATE SET
                        title=excluded.title,content=excluded.content,publisher=excluded.publisher,country=excluded.country''',row)
                else:
                    # Avoid resurrecting articles deleted by another session.
                    if not conn.execute("SELECT 1 FROM documents WHERE document_id=? AND document_type='Article' AND content=?",row).fetchone(): continue
                conn.execute('DELETE FROM entities WHERE document_id=?',(did,))
                conn.executemany('''INSERT INTO entities(document_id,entity_text,entity_type,start_char,end_char)
                    VALUES(?,?,?,?,?)''',[(did,r['Entity'],r['Type'],r['Start'],r['End']) for r in records])
                conn.execute('''INSERT INTO entity_index_versions(document_id,version) VALUES(?,?)
                    ON CONFLICT(document_id) DO UPDATE SET version=excluded.version''',(did,NER_VERSION))
                processed+=1
        if progress_callback: progress_callback(min(offset+len(batch),total),total)
    return {'processed':processed,'failed':len(errors),'errors':errors,'total':total}
