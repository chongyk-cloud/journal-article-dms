"""On-demand research discovery from an article; never writes to the entity index."""
import re
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
from scipy.sparse import csr_matrix
import streamlit as st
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


# Corpus-derived profiles: each field is represented by its journal titles, not a
# hard-coded list of domain synonyms. Cache only public journal metadata.
PROFILE_STOP = STOP | {'international','review','reviews','proceedings','letters',
                       'bulletin','annals','transactions','quarterly','annual','advances',
                       'science','sciences','scientific','general','miscellaneous'}


def profile_tokens(text):
    result=[]
    for w in re.findall(r'\b[^\W\d_]+\b', norm(text)):
        if len(w)<3 or w in PROFILE_STOP: continue
        # Small plural normalization; do not conflate unrelated word stems.
        if len(w)>5 and w.endswith('ies'): w=w[:-3]+'y'
        elif len(w)>4 and w.endswith('s') and not w.endswith(('ss','us','is')): w=w[:-1]
        result.append(w)
    return result


@st.cache_resource(show_spinner=False, max_entries=2)
def build_field_profiles(signature):
    keys=sorted({k for _,labels in signature for k in labels})
    if not keys or not signature: return None
    index={k:i for i,k in enumerate(keys)}
    vectorizer=TfidfVectorizer(analyzer=profile_tokens, sublinear_tf=True, max_features=20000)
    titles=[t for t,_ in signature]
    try:
        matrix=vectorizer.fit_transform(titles+keys)
    except ValueError:
        return None
    rr=[]; cc=[]
    for j,(_,labels) in enumerate(signature):
        for k in labels: rr.append(index[k]); cc.append(j)
    memberships=csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(keys),len(titles)))
    # Average titles within each field and include its own classification name.
    counts=np.asarray(memberships.sum(axis=1)).ravel()
    profiles=memberships @ matrix[:len(titles)]
    profiles=profiles.multiply((1/np.maximum(counts,1))[:,None]).tocsr()
    profiles=normalize(profiles + .25*matrix[len(titles):])
    return keys,vectorizer,profiles


def _passages(content):
    # Cover the text rather than using the two most convenient excerpts.
    words=sample_text(content).split()
    return [' '.join(words[i:i+85]) for i in range(0,len(words),85) if words[i:i+85]]


def publication_evidence(content, entities, records):
    """Use explicitly identified source journals, not arbitrary bibliography mentions."""
    if not records:
        return {}, {}
    # The main publication is typically introduced in the lead/abstract. Do not
    # scan the reference list or treat every journal mentioned as the main topic.
    lead = norm(' '.join(sample_text(content).split()[:350]))
    named = {norm(e['Entity']) for e in entities if e['Type'] == 'JOURNAL'}
    evidence, sources = {}, {}
    for row, labels in records:
        name = str(row['Title']).strip()
        key = norm(name)
        if not key or key not in lead:
            continue
        # Require an explicit publication cue even for a NER-recognised journal.
        # Match whole titles, including punctuation, and avoid generic word hits.
        pattern = r'\b(?:published|appeared|reported)\s+in\s+(?:the\s+)?(?:journal\s+)?' + re.escape(key) + r'(?!\w)'
        if not re.search(pattern, lead):
            continue
        # A short ambiguous title needs either NER corroboration or a journal cue.
        if len(key.split()) == 1 and key not in named and not re.search(
            r'\b(?:published|appeared|reported)\s+in\s+(?:the\s+)?journal\s+' + re.escape(key) + r'(?!\w)', lead):
            continue
        area = norm(row.get('Best Subject Area', ''))
        for label in labels:
            weight = .42 if label != area else .32
            if weight > evidence.get(label, 0):
                evidence[label] = weight
                sources[label] = name
    return evidence, sources


def discover_topics(article,entities,fields,limit=5,records=None):
    title=str(article['title']); content=sample_text(article['content'])
    passages=_passages(content)
    if not fields or not (title.strip() or content): return [],False
    # Frequency and coverage are more useful than a single entity occurrence.
    explicit=Counter(norm(e['Entity']) for e in entities if e['Type']=='RESEARCH_FIELD')
    keys=sorted(fields); semantic_error=False; semantic={}; profile={}
    cited, source_names = publication_evidence(article['content'], entities, records)
    if records:
        signature=tuple((str(row['Title']),tuple(sorted(labels))) for row,labels in records)
        fitted=build_field_profiles(signature)
        if fitted:
            pk,vec,profiles=fitted
            body=vec.transform([content]); body_scores=(profiles @ body.T).toarray().ravel()
            title_scores=(profiles @ vec.transform([title]).T).toarray().ravel()
            # The title is helpful but can be a generic filename; body has priority.
            combined=.8*body_scores+.2*title_scores
            profile=dict(zip(pk,combined))
    try:
        names=tuple(fields[k] for k in keys)
        vectors=np.asarray(encode_entities(names))
        inputs=([title[:400]] if title.strip() else [])+passages
        if inputs:
            vv=np.asarray(load_semantic_model().encode(inputs,normalize_embeddings=True,show_progress_bar=False))
            sims=vectors @ vv.T
            body=sims[:,1:] if title.strip() and passages else sims
            # Whole-document agreement, not the maximum similarity of one sentence.
            mean=body.mean(axis=1)
            coverage=(body>=.34).mean(axis=1)
            title_sim=sims[:,0] if title.strip() else mean
            semantic=dict(zip(keys,.75*mean+.15*title_sim+.10*coverage))
    except Exception as exc:
        semantic_error=True
        print('Article semantic analysis unavailable:',repr(exc))
    candidates=[]
    for key in keys:
        phrase=r'(?<!\w)'+re.escape(key)+r'(?!\w)'
        mentions=len(re.findall(phrase,norm(content)))
        title_match=bool(re.search(phrase,norm(title)))
        spread=sum(bool(re.search(phrase,norm(p))) for p in passages)
        repeated=mentions>=2 and spread>=min(2,len(passages))
        # A single occurrence (even NER-tagged) cannot create a recommendation.
        direct=(.32 if title_match else 0)+(.28 if repeated else 0)+(.06 if repeated and explicit[key] else 0)
        lex=float(profile.get(key,0))
        sem=float(semantic.get(key,0))
        # Field profile cosine is typically small; bounded evidence scaling.
        corpus=min(1.,lex/.28)
        sem_support=max(0.,min(1.,(sem-.20)/.35))
        # Citation evidence is a corroborating domain signal; an incidental
        # mention alone still cannot qualify a field.
        citation = cited.get(key, 0.)
        score=.56*corpus+.30*sem_support+direct+citation
        if not (citation or title_match or repeated or lex>=.105 or (sem>=.43 and lex>=.045)):
            continue
        if citation: reason='Publication classification: '+source_names[key]
        elif title_match: reason='Research field in article title'
        elif repeated: reason='Repeated research field across article excerpts'
        elif lex>=.105: reason='Article vocabulary matches journal field profile'
        else: reason='Semantic similarity supported by article vocabulary'
        candidates.append((key,score,reason))
    candidates.sort(key=lambda x:(-x[1],x[0]))
    if not candidates: return [],semantic_error
    # Do not fill five slots with weak secondary topics.
    best=candidates[0][1]
    ranked=[(k,sc,why) for k,sc,why in candidates if sc>=max(.22,.58*best)][:limit]
    return [{'Topic':fields[k],'Evidence':why,'Score':round(score,4)} for k,score,why in ranked],semantic_error


def recommend_journals(topics,records,limit=8,article=None):
    scores={norm(t['Topic']):float(t['Score']) for t in topics}
    if not scores: return []
    primary=norm(topics[0]['Topic'])
    out=[]
    candidates=[(row,labels) for row,labels in records if labels & scores.keys()]
    # A journal's title offers a secondary signal within the relevant taxonomy.
    title_sim=np.zeros(len(candidates))
    if article and candidates:
        try:
            corpus=[str(row['Title']) for row,_ in candidates]+[str(article['title'])+' '+sample_text(article['content'])]
            mat=TfidfVectorizer(analyzer=profile_tokens,sublinear_tf=True).fit_transform(corpus)
            title_sim=(mat[:-1] @ mat[-1].T).toarray().ravel()
        except ValueError: pass
    for i,(row,labels) in enumerate(candidates):
        hits=sorted(labels & scores.keys(),key=lambda k:(-scores[k],k))
        rank=max(scores[k] for k in hits)+.15*float(title_sim[i])
        # Primary-topic journals always rank before secondary-only matches.
        # No bonus for accumulating weaker classification labels.
        out.append((primary in hits,rank,str(row['Title']),str(row['Document_ID']),{
            'Document_ID':str(row['Document_ID']),'Journal':str(row['Title']),
            'Matched fields':' | '.join(next(t['Topic'] for t in topics if norm(t['Topic'])==k) for k in hits),
            'Country':row['Country'],'Quartile':row['Best Quartile'],'SJR':row['SJR-index']}))
    out.sort(key=lambda x:(-int(x[0]),-x[1],x[2].casefold(),x[3]))
    return [x[4] for x in out[:limit]]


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
    topics,semantic_error=discover_topics(article,entities,fields,records=records)
    related,compared=recommend_articles(article)
    return {'topics':topics,'keyphrases':keyphrases(article['title'],article['content']),
            'journals':recommend_journals(topics,records,article=article),'articles':related,
            'compared':compared,'semantic_error':semantic_error}
