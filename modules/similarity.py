"""Entity fallback and academic topic discovery, using indexed entities only."""
import re
import streamlit as st
from rapidfuzz import fuzz
from modules.database import get_connection

ALIASES={'ai':('Artificial Intelligence','RESEARCH_FIELD'),'ml':('Machine Learning','RESEARCH_FIELD'),
         'nlp':('Natural Language Processing','RESEARCH_FIELD'),'uk':('United Kingdom','GPE'),
         'usa':('United States','GPE'),'us':('United States','GPE'),
         'iot':('Internet of Things','RESEARCH_FIELD')}
# Small, explicit domain vocabulary; generic semantic retrieval works beyond these entries.
TOPICS={
 'plant':['Plant Science','Agronomy and Crop Science','Horticulture','Forestry','Agricultural and Biological Sciences'],
 'agriculture':['Agronomy and Crop Science','Agricultural and Biological Sciences','Plant Science','Soil Science','Horticulture'],
 'botany':['Plant Science','Horticulture','Agronomy and Crop Science'],
 'farming':['Agronomy and Crop Science','Agricultural and Biological Sciences','Soil Science','Horticulture'],
 'deep learning':['Artificial Intelligence','Computer Science','Computer Vision and Pattern Recognition'],
 'machine learning':['Artificial Intelligence','Computer Science','Computer Vision and Pattern Recognition'],
 'healthcare':['Medicine','Health Professions','Public Health, Environmental and Occupational Health'],
 'artificial intelligence':['Artificial Intelligence','Computer Science','Computer Vision and Pattern Recognition'],
 'crops':['Agronomy and Crop Science','Plant Science','Soil Science'],
}

def norm(s): return ' '.join(s.casefold().split())

def topic_key(query):
    q=norm(query)
    if q in TOPICS: return q
    if q.endswith('s') and q[:-1] in TOPICS: return q[:-1]
    if len(q)>=5:
        best=max(TOPICS,key=lambda t:fuzz.ratio(q,t))
        if fuzz.ratio(q,best)>=90: return best
    return None

def is_topic_query(query):
    return topic_key(query) is not None or (norm(query) in ALIASES and ALIASES[norm(query)][1]=='RESEARCH_FIELD')

@st.cache_resource
def load_semantic_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu')

@st.cache_data(show_spinner=False,max_entries=3)
def encode_entities(entity_names):
    return load_semantic_model().encode(list(entity_names),batch_size=32,normalize_embeddings=True,show_progress_bar=False)


def get_candidate_entities(entity_type=None,document_type=None):
    conditions=[]; params=[]
    if entity_type: conditions.append('e.entity_type = ?'); params.append(entity_type)
    if document_type: conditions.append('d.document_type = ?'); params.append(document_type)
    where='WHERE '+' AND '.join(conditions) if conditions else ''
    with get_connection() as conn:
        return conn.execute(f'''SELECT MIN(e.entity_text),e.entity_type
            FROM entities e JOIN documents d ON e.document_id=d.document_id {where}
            GROUP BY e.entity_text COLLATE NOCASE,e.entity_type
            ORDER BY e.entity_text COLLATE NOCASE,e.entity_type''',params).fetchall()


def suggest_entities(query,entity_type=None,document_type=None,top_k=5):
    q=norm(query)
    if not q: return []
    candidates=get_candidate_entities(entity_type,document_type)
    if not candidates: return []
    available={(norm(n),t):(n,t) for n,t in candidates}
    results=[]; seen=set()
    def add(name,label,method,score=None):
        key=(norm(name),label)
        if key in seen: return
        seen.add(key)
        row={'Entity':name,'Type':label,'Method':method}
        if score is not None: row['Score']=round(float(score),3)
        results.append(row)
    def lookup(name,label,method):
        hit=available.get((norm(name),label))
        if hit: add(*hit,method)
    # Prefer expansion into a research field rather than a similar-looking journal title.
    alias=ALIASES.get(q)
    expanded=alias[0] if alias and (entity_type is None or entity_type==alias[1]) else query
    if alias: lookup(*alias,'Abbreviation expansion')
    topic=topic_key(expanded) if entity_type in (None,'RESEARCH_FIELD') else None
    if topic:
        for target in TOPICS[topic]:
            lookup(target,'RESEARCH_FIELD','Related academic topic' if norm(expanded)==topic else 'Corrected / related academic topic')
        if results: return results[:top_k]
    if results: return results[:top_k]
    # Strong spelling matches; very short words are not treated as typos of titles.
    fuzzy=[]
    if len(q)>=5:
        for name,label in candidates:
            score=fuzz.ratio(norm(expanded),norm(name))
            if score>=90:
                fuzzy.append((score,label=='RESEARCH_FIELD',name,label))
        for score,_,name,label in sorted(fuzzy,reverse=True)[:top_k]:
            add(name,label,'Spelling similarity',score/100)
        if results: return results[:top_k]
    # Topic phrase matching uses whole words, not substrings (plant != transplantation).
    fields=[(n,t) for n,t in candidates if t=='RESEARCH_FIELD']
    if entity_type in (None,'RESEARCH_FIELD'):
        words=set(re.findall(r'\b\w+\b',norm(expanded)))
        for name,label in fields:
            if words and words <= set(re.findall(r'\b\w+\b',norm(name))):
                add(name,label,'Academic topic match')
        if len(results)>=top_k: return results[:top_k]
    # Compare meaning within the academic taxonomy first. For named-entity queries,
    # the user can select the intended entity category; no hard-coded geography.
    def semantic(pool,threshold):
        if not pool: return
        names=tuple(n for n,_ in pool)
        vectors=encode_entities(names)
        v=load_semantic_model().encode(expanded,normalize_embeddings=True)
        scores=vectors @ v
        for i in scores.argsort()[::-1][:top_k]:
            if float(scores[i])>=threshold:
                add(*pool[i],'Semantic similarity',scores[i])
    if entity_type in (None,'RESEARCH_FIELD') and fields:
        semantic(fields,0.45)
    if not results:
        # Exclude low-value numeric entities; avoid treating one-word titles as topics.
        pool=[(n,t) for n,t in candidates if t not in {'CARDINAL','ORDINAL','QUANTITY','PERCENT','MONEY','TIME'}]
        if entity_type is None:
            pool=[(n,t) for n,t in pool if t!='JOURNAL' or len(n.split())>1]
        semantic(pool,0.48)
    return results[:top_k]
