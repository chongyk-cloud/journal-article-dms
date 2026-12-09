"""On-demand research discovery from an article; never writes to the entity index."""
import re
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from modules.ner import category_lookup
from modules.similarity import norm, encode_entities, load_semantic_model
from modules.database import get_connection

STOP = set(ENGLISH_STOP_WORDS) | {'study','research','article','paper','results','method','methods','data','using','based','journal','analysis','approach','proposed','used','et','al','doi','abstract','introduction','conclusion','copyright','references','figure','table'}


def tokens(text):
    return [w for w in re.findall(r'\b[^\W\d_]+\b', norm(text)) if len(w)>2 and w not in STOP]


def sample_text(text):
    # Prefer abstract and early prose, avoid the bibliography when identifiable.
    text = re.split(r'(?im)^\s*(?:references|bibliography|works cited)\s*:?\s*$', str(text), maxsplit=1)[0]
    return ' '.join(text.split()[:900])


def keyphrases(title, content, limit=10):
    """Frequency-based phrase extraction, not generative summarisation."""
    title_words = set(tokens(title))
    counts = Counter()
    for line in re.split(r'[.!?;:\n]', sample_text(content)):
        seq = re.findall(r'\b[^\W\d_]+\b', norm(line))
        for size in (1,2,3):
            for i in range(len(seq)-size+1):
                phrase = seq[i:i+size]
                if any(w in STOP or len(w)<3 for w in phrase): continue
                counts[' '.join(phrase)] += 1
    for w in title_words:
        counts[w] += 1
    scored = [(n*(1+0.25*(len(p.split())-1)) + 0.75*len(set(p.split())&title_words),p)
              for p,n in counts.items() if n>=2 or set(p.split())<=title_words]
    result=[]
    for _,p in sorted(scored,key=lambda x:(-x[0],x[1])):
        if any(set(p.split()) <= set(q.split()) for q in result): continue
        result.append(p)
        if len(result)>=limit: break
    return result


def journal_taxonomy(df, raw_df):
    """Derive the field vocabulary and per-journal labels from the CSV."""
    lookup=category_lookup(raw_df)
    fields={}; records=[]
    for row in df[['Document_ID','Title','Best Subject Area','Best Categories','Country','Best Quartile','SJR-index']].to_dict('records'):
        area=row['Best Subject Area']; cats=row['Best Categories']
        area='' if pd.isna(area) else str(area).strip()
        cats='' if pd.isna(cats) else str(cats).strip()
        labels=[area]+lookup.get(cats,[cats])
        keys=set()
        for label in labels:
            if label:
                key=norm(label); fields.setdefault(key,label); keys.add(key)
        records.append((row,keys))
    return fields,records


def _field_lexical(label,title,content,explicit):
    key=norm(label)
    if key in explicit: return .97,'Recognised research-field entity'
    phrase=r'(?<!\w)'+re.escape(key)+r'(?!\w)'
    if re.search(phrase,norm(title)): return .93,'Research field mentioned in title'
    if re.search(phrase,norm(content)): return .86,'Research field mentioned in article text'
    ft=set(tokens(label)); tt=set(tokens(title)); ct=set(tokens(content))
    if not ft: return 0.,''
    # Partial lexical evidence must be specific; a lone shared word is weak.
    if len(ft)>=2 and ft<=tt: return .81,'Academic field words in title'
    if len(ft)>=2 and ft<=ct: return .68,'Academic field words in article'
    return 0.,''


def discover_topics(article,entities,fields,limit=5):
    title=str(article['title']); content=sample_text(article['content'])
    explicit={norm(e['Entity']) for e in entities if e['Type']=='RESEARCH_FIELD'}
    candidates={}
    for key,label in fields.items():
        score,reason=_field_lexical(label,title,content,explicit)
        if score: candidates[key]=(score,reason)
    semantic_error=False
    if fields and (title.strip() or content):
        try:
            names=tuple(fields[k] for k in sorted(fields)); keys=sorted(fields)
            vectors=np.asarray(encode_entities(names))
            words=content.split()
            # Separate chunks keep the input inside MiniLM's effective token budget.
            chunks=[(' '.join(words[i:i+100])) for i in range(0,min(len(words),500),100)]
            passages=[title[:400]]+chunks if title.strip() else chunks
            passages=[p for p in passages if p.strip()]
            if passages:
                vec=np.asarray(load_semantic_model().encode(passages,normalize_embeddings=True,show_progress_bar=False))
                scores=vectors @ vec.T
                # Mean across best two excerpts reduces single-passage noise.
                best=np.sort(scores,axis=1)[:,-min(2,scores.shape[1]):].mean(axis=1)
                for i in np.argsort(-best,kind='stable')[:max(limit*3,15)]:
                    similarity=float(best[i])
                    if similarity>=.40:
                        weight=.48+.46*min(similarity,1.)
                        key=keys[i]
                        if key not in candidates or weight>candidates[key][0]:
                            candidates[key]=(weight,'Semantic similarity to article excerpts')
        except Exception as exc:
            semantic_error=True
            print('Article semantic analysis unavailable:',repr(exc))
    ranked=sorted(candidates.items(),key=lambda x:(-x[1][0],x[0]))[:limit]
    return [{'Topic':fields[k],'Evidence':why,'Score':round(score,4)} for k,(score,why) in ranked],semantic_error


def recommend_journals(topics,records,limit=8):
    scores={norm(t['Topic']):float(t['Score']) for t in topics}
    out=[]
    for row,labels in records:
        hits=sorted(labels & scores.keys(),key=lambda k:(-scores[k],k))
        if not hits: continue
        rank=max(scores[k] for k in hits)+.025*min(len(hits)-1,4)
        out.append((rank,str(row['Title']),str(row['Document_ID']),{
            'Document_ID':str(row['Document_ID']),'Journal':str(row['Title']),
            'Matched fields':' | '.join(next(t['Topic'] for t in topics if norm(t['Topic'])==k) for k in hits),
            'Country':row['Country'],'Quartile':row['Best Quartile'],'SJR':row['SJR-index']}))
    out.sort(key=lambda x:(-x[0],x[1].casefold(),x[2]))
    return [x[3] for x in out[:limit]]


def recommend_articles(article,limit=5,max_candidates=200):
    """Content-based TF-IDF cosine similarity over a bounded collection of articles."""
    with get_connection() as conn:
        rows=conn.execute("""SELECT document_id,title,content FROM documents
            WHERE document_type='Article' AND document_id<>?
            ORDER BY created_at DESC,document_id LIMIT ?""",(article['document_id'],max_candidates)).fetchall()
    if not rows: return [],0
    texts=[str(article['title'])+' '+str(article['title'])+' '+sample_text(article['content'])]
    texts.extend(str(t)+' '+str(t)+' '+sample_text(c) for _,t,c in rows)
    try:
        matrix=TfidfVectorizer(stop_words=sorted(STOP),ngram_range=(1,2),max_features=16000,sublinear_tf=True).fit_transform(texts)
        similarities=(matrix[1:] @ matrix[0].T).toarray().ravel()
    except ValueError:
        return [],len(rows)
    source_counts=Counter(tokens(texts[0])); source=set(source_counts); output=[]
    for i in np.argsort(-similarities,kind='stable'):
        if similarities[i]<.12: continue
        did,title,_=rows[i]
        common=source & set(tokens(texts[i+1]))
        # Explain the overlap with frequent non-stopword concepts.
        shared=sorted(common,key=lambda w:(-source_counts[w],w))[:6]
        output.append({'Document_ID':did,'Article':title,'Shared concepts':', '.join(shared) or 'Similar text','Similarity':round(float(similarities[i]),3)})
        if len(output)>=limit: break
    return output,len(rows)


def analyse_article(article,entities,df,raw_df):
    fields,records=journal_taxonomy(df,raw_df)
    topics,semantic_error=discover_topics(article,entities,fields)
    related,compared=recommend_articles(article)
    return {'topics':topics,'keyphrases':keyphrases(article['title'],article['content']),
            'journals':recommend_journals(topics,records),'articles':related,
            'compared':compared,'semantic_error':semantic_error}
