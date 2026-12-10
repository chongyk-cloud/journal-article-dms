"""Dynamic entity discovery using indexed fields, semantic similarity and co-classification."""
import re
import unicodedata
from collections import defaultdict
import numpy as np
import streamlit as st
from rapidfuzz import fuzz
from modules.database import get_connection

ALIASES = {
    'ai': ('Artificial Intelligence', 'RESEARCH_FIELD'),
    'ml': ('Machine Learning', 'RESEARCH_FIELD'),
    'nlp': ('Natural Language Processing', 'RESEARCH_FIELD'),
    'iot': ('Internet of Things', 'RESEARCH_FIELD'),
    'uk': ('United Kingdom', 'GPE'),
    'usa': ('United States', 'GPE'),
    'us': ('United States', 'GPE'),
}
LOW_VALUE = {'CARDINAL','ORDINAL','QUANTITY','PERCENT','MONEY','TIME','DATE'}
STOP = {'a','an','the','of','and','for','in','on','about','research','study','studies','journals','articles'}


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', str(text)).casefold().split())


def words(text):
    return [w for w in re.findall(r'\b\w+\b', norm(text)) if w not in STOP]


@st.cache_resource
def load_semantic_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')


@st.cache_data(show_spinner=False, max_entries=4)
def encode_entities(names):
    return load_semantic_model().encode(list(names), batch_size=32,
        normalize_embeddings=True, show_progress_bar=False)


@st.cache_data(show_spinner=False, max_entries=128)
def encode_query(text):
    return load_semantic_model().encode(text, normalize_embeddings=True,
        show_progress_bar=False)


def get_candidate_entities(entity_type=None, document_type=None):
    conditions, params = [], []
    if entity_type:
        conditions.append('e.entity_type = ?'); params.append(entity_type)
    if document_type:
        conditions.append('d.document_type = ?'); params.append(document_type)
    where = 'WHERE ' + ' AND '.join(conditions) if conditions else ''
    with get_connection() as conn:
        return conn.execute(f'''SELECT MIN(e.entity_text), e.entity_type
            FROM entities e JOIN documents d ON e.document_id=d.document_id {where}
            GROUP BY e.entity_text COLLATE NOCASE, e.entity_type
            ORDER BY e.entity_text COLLATE NOCASE, e.entity_type''', params).fetchall()


def related_fields(seeds, document_type=None):
    """Data-derived Jaccard association on document-level field co-occurrences."""
    if not seeds:
        return []
    scope = 'AND d.document_type = ?' if document_type else ''
    scope_params = [document_type] if document_type else []
    with get_connection() as conn:
        totals = {norm(name): n for name,n in conn.execute(f'''
            SELECT e.entity_text, COUNT(DISTINCT e.document_id)
            FROM entities e JOIN documents d ON d.document_id=e.document_id
            WHERE e.entity_type='RESEARCH_FIELD' {scope}
            GROUP BY e.entity_text COLLATE NOCASE''', scope_params)}
        associations = {}
        for seed in seeds:
            seed_n = totals.get(norm(seed),0)
            if not seed_n:
                continue
            rows = conn.execute(f'''
                SELECT b.entity_text, COUNT(DISTINCT a.document_id)
                FROM entities a JOIN entities b ON a.document_id=b.document_id
                JOIN documents d ON d.document_id=a.document_id
                WHERE a.entity_type='RESEARCH_FIELD' AND b.entity_type='RESEARCH_FIELD'
                  AND a.entity_text = ? COLLATE NOCASE
                  AND b.entity_text != a.entity_text COLLATE NOCASE {scope}
                GROUP BY b.entity_text COLLATE NOCASE''', [seed]+scope_params).fetchall()
            for name, overlap in rows:
                union = seed_n + totals.get(norm(name),0) - overlap
                jaccard = overlap/union if union else 0
                if overlap < 2 or jaccard < .075:
                    continue
                key = norm(name)
                if key not in associations or jaccard > associations[key][1]:
                    associations[key] = (name,jaccard,seed,overlap)
    return sorted(associations.values(), key=lambda x:(-x[1],-x[3],norm(x[0])))


def lexical_field_score(query, field):
    """Whole-word overlap and cautious per-word fuzzy matching; no domain map."""
    q, f = words(query), words(field)
    if not q or not f:
        return 0.0
    if norm(query) == norm(field):
        return .98
    scores = []
    for token in q:
        if token in f or (len(token)>3 and (token.rstrip('s') in f or token+'s' in f)):
            scores.append(1.0)
        elif len(token)>=5:
            best = max(fuzz.ratio(token, word)/100 for word in f)
            scores.append(best if best >= .80 else 0)
        else:
            scores.append(0)
    # Require coverage of the whole query rather than one incidental word.
    if min(scores) == 0:
        return 0.0
    return (.88 if min(scores)==1 else .76) - .015*min(5,max(0,len(f)-len(q)))


def _base_search_plan(query, entity_type=None, document_type=None, top_k=8):
    """Exact entities + scored expansions. Scores are heuristic ranking signals, not probabilities."""
    q = norm(query)
    plan = {'query':query,'expanded_query':query,'matches':[], 'semantic_error':False}
    if not q:
        return plan
    candidates = get_candidate_entities(entity_type, document_type)
    if not candidates:
        return plan
    available = {(norm(n),t):(n,t) for n,t in candidates}
    matches = {}

    def add(name, label, method, score, exact=False):
        hit = available.get((norm(name),label))
        if not hit:
            return
        name,label = hit
        key = (norm(name),label)
        item = {'Entity':name,'Type':label,'Method':method,
                'Score':round(float(score),4),'Exact':bool(exact)}
        old = matches.get(key)
        if old is None or (item['Exact'],item['Score']) > (old['Exact'],old['Score']):
            matches[key] = item

    for name,label in candidates:
        if norm(name)==q:
            add(name,label,'Exact entity',1.0,True)
    alias = ALIASES.get(q)
    if alias and (entity_type is None or entity_type==alias[1]):
        expanded = alias[0]
        add(*alias,'Abbreviation expansion',.98)
    else:
        alias = None
        expanded = query
    plan['expanded_query'] = expanded
    exact_types = {m['Type'] for m in matches.values() if m['Exact']}
    fields = [(n,t) for n,t in candidates if t=='RESEARCH_FIELD']
    eq = norm(expanded)

    # Whole-entity spelling correction, rather than substring matching.
    corrections = []
    if len(eq)>=4:
        for name,label in candidates:
            if label in LOW_VALUE or norm(name)==eq:
                continue
            score = fuzz.ratio(eq,norm(name))/100
            if score >= .90:
                corrections.append((score,name,label))
    corrections.sort(key=lambda x:(-x[0],norm(x[1]),x[2]))
    named_correction = next((x for x in corrections if x[2] in {'GPE','LOC','PERSON','ORG'}),None)
    # Known person/organisation/location intent should not be expanded into an unrelated topic.
    named_intent = (alias and alias[1]!='RESEARCH_FIELD') or (
        exact_types and 'RESEARCH_FIELD' not in exact_types and bool(exact_types-{'JOURNAL'}))
    if (not exact_types and named_correction and named_correction[0]>=.90 and not alias
            and not any(lexical_field_score(expanded,n)>0 for n,_ in fields)):
        named_intent = True
    allow_fields = entity_type in (None,'RESEARCH_FIELD') and not named_intent

    if allow_fields:
        for name,label in fields:
            score = lexical_field_score(expanded,name)
            if score:
                add(name,label,'Academic field / word match',score)
        for score,name,label in corrections:
            if label=='RESEARCH_FIELD':
                add(name,label,'Spelling correction',.93*score)

    def semantic(pool, threshold, limit):
        if not pool:
            return
        try:
            names = tuple(n for n,_ in pool)
            vectors = encode_entities(names)
            similarities = np.asarray(vectors @ encode_query(expanded))
            for i in np.argsort(-similarities,kind='stable')[:limit]:
                score = float(similarities[i])
                if score >= threshold:
                    # Map cosine to an internal score below exact and strong lexical matches.
                    add(*pool[i],'Semantic similarity',.45+.45*min(1.0,score))
        except Exception as exc:
            plan['semantic_error'] = True
            print('Semantic search unavailable:',repr(exc))

    association_keys = []
    if allow_fields and fields:
        semantic(fields,.45,top_k)
        # Discover related classifications from the actual indexed collection.
        seed_rows = sorted((m for m in matches.values() if m['Type']=='RESEARCH_FIELD'),
            key=lambda m:-m['Score'])
        seeds = [m['Entity'] for m in seed_rows[:2] if m['Score']>=.68]
        for name,jaccard,seed,overlap in related_fields(seeds,document_type)[:top_k]:
            add(name,'RESEARCH_FIELD',f'Co-classified with {seed}',.58+.35*jaccard)
            association_keys.append((norm(name),'RESEARCH_FIELD'))

    field_matches = any(m['Type']=='RESEARCH_FIELD' for m in matches.values())
    if not field_matches or entity_type not in (None,'RESEARCH_FIELD'):
        allowed_types = ({alias[1]} if alias else (exact_types-{'JOURNAL'} if named_intent and exact_types else None))
        if named_intent and not allowed_types and named_correction:
            allowed_types={named_correction[2]}
        for score,name,label in corrections[:top_k*3]:
            if allowed_types and label not in allowed_types:
                continue
            # Keep existing exact matches, and add alternate spellings where appropriate.
            add(name,label,'Spelling correction',.93*score)
        # For an absent named entity use semantic alternatives; avoid embedding 18k journal titles by default.
        if not matches:
            pool = [(n,t) for n,t in candidates if t not in LOW_VALUE
                    and (not allowed_types or t in allowed_types)
                    and (entity_type=='JOURNAL' or t!='JOURNAL')]
            semantic(pool,.49,top_k)

    ranked = sorted(matches.values(),key=lambda m:(not m['Exact'],-m['Score'],norm(m['Entity']),m['Type']))
    exact = [m for m in ranked if m['Exact']]
    related = [m for m in ranked if not m['Exact']]
    # Reserve up to two slots for observed field relationships, so a long list
    # of embedding matches cannot hide all data-derived associations.
    selected = related[:top_k]
    if top_k >= 4 and association_keys:
        required = [matches[k] for k in association_keys[:2] if k in matches and not matches[k]['Exact']]
        required_keys = {(norm(m['Entity']),m['Type']) for m in required}
        selected = required + [m for m in related if (norm(m['Entity']),m['Type']) not in required_keys][:top_k-len(required)]
        selected.sort(key=lambda m:(-m['Score'],norm(m['Entity']),m['Type']))
    plan['matches'] = exact + selected
    return plan


# Supplement unfamiliar academic terms with actual catalogue evidence.
# No subject-specific mappings, external requests, or new dependencies.
_TITLE_STOP = STOP | {'journal','international','review','reviews','annual',
    'science','sciences','research','academic','publication','proceedings',
    'find','show','me','please','papers','paper','related','topics'}


def _title_terms(text):
    return [w for w in re.findall(r'[^\W_]+', norm(text)) if w not in _TITLE_STOP]


def _same_word(a, b):
    return a == b or (len(a) > 3 and len(b) > 3 and
        (a == b+'s' or b == a+'s' or a == b+'es' or b == a+'es'))


def catalogue_topic_evidence(query, document_type=None, limit=4, include_titles=False):
    """Map uncommon terms in journal titles to their indexed research fields.

    Whole-query token coverage is required. Spelling alternatives are used only
    if no exact-token titles exist, with a conservative per-token threshold.
    Broad classifications are penalised by corpus prevalence.
    """
    if document_type == 'Article' or limit <= 0:
        return []
    tokens = _title_terms(query)
    if not tokens or len(tokens)>6 or not any(len(t)>=4 for t in tokens):
        return []
    # A journal title is evidence only if it is actually in the indexed corpus.
    with get_connection() as conn:
        titles = conn.execute("""SELECT d.document_id,d.title FROM documents d
            WHERE d.document_type='Journal' AND EXISTS
            (SELECT 1 FROM entities e WHERE e.document_id=d.document_id
             AND e.entity_type='RESEARCH_FIELD')""").fetchall()
        hit_ids = []
        title_words = [(did, set(_title_terms(title))) for did,title in titles]
        for did, terms in title_words:
            if terms and all(any(_same_word(t,w) for w in terms) for t in tokens):
                hit_ids.append(did)
        fuzzy = False
        if not hit_ids and any(len(t)>=7 for t in tokens):
            # Memoise token comparisons across repeated title vocabulary.
            memo = {}
            def token_match(t,w):
                key=(t,w)
                if key not in memo:
                    memo[key]=_same_word(t,w) or (min(len(t),len(w))>=7
                        and t[0]==w[0] and fuzz.ratio(t,w)>=90)
                return memo[key]
            for did,terms in title_words:
                if terms and all(any(token_match(t,w) for w in terms) for t in tokens):
                    hit_ids.append(did)
            fuzzy = bool(hit_ids)
        if not hit_ids:
            return []
        import json
        rows = conn.execute("""SELECT MIN(e.entity_text), COUNT(DISTINCT e.document_id),
            COUNT(DISTINCT CASE WHEN e.document_id IN (SELECT value FROM json_each(?))
            THEN e.document_id END) AS support
            FROM entities e JOIN documents d ON d.document_id=e.document_id
            WHERE d.document_type='Journal' AND e.entity_type='RESEARCH_FIELD'
            GROUP BY e.entity_text COLLATE NOCASE HAVING support>0""",
            [json.dumps(hit_ids)]).fetchall()
    # Prefer fields concentrated among the matching titles, not very broad labels.
    ranked=[]
    for name,total,support in rows:
        coverage=support/len(hit_ids)
        specificity=support/max(1,total)
        strength=coverage*(.65+.35*min(1.0,specificity*20))
        if 'miscellaneous' in norm(name): strength *= .8
        ranked.append((strength,support,name))
    ranked.sort(key=lambda x:(-x[0],-x[1],norm(x[2])))
    out=[]
    if include_titles:
        import json
        with get_connection() as conn:
            title_matches=conn.execute("""SELECT DISTINCT e.entity_text FROM entities e
                JOIN documents d ON d.document_id=e.document_id
                WHERE d.document_type='Journal' AND e.entity_type='JOURNAL'
                AND e.document_id IN (SELECT value FROM json_each(?))
                AND e.entity_text=d.title COLLATE NOCASE
                ORDER BY LENGTH(e.entity_text),e.entity_text COLLATE NOCASE LIMIT 3""",
                [json.dumps(hit_ids)]).fetchall()
        for (title,) in title_matches:
            out.append({'Entity':title,'Type':'JOURNAL',
                'Method':'Specialised journal-title spelling match' if fuzzy else 'Specialised journal-title match',
                'Score':.84 if fuzzy else .92,'Exact':False})
    for strength,support,name in ranked[:limit]:
        reason=('Specialised journal-title spelling match' if fuzzy else
                'Specialised journal-title evidence')
        out.append({'Entity':name,'Type':'RESEARCH_FIELD',
                    'Method':f'{reason} ({support} indexed journal(s))',
                    'Score':round((.69 if fuzzy else .75)+.10*strength,4),
                    'Exact':False})
    return out


def build_search_plan(query, entity_type=None, document_type=None, top_k=8):
    """Keep normal hybrid matching; supplement weak topic evidence conservatively."""
    plan=_base_search_plan(query,entity_type,document_type,top_k)
    if top_k<=0 or entity_type not in (None,'RESEARCH_FIELD') or document_type=='Article':
        return plan
    existing=plan['matches']
    if not norm(query) or norm(query) in ALIASES:
        return plan
    if any(m['Exact'] and m['Type'] not in ('JOURNAL','RESEARCH_FIELD') for m in existing):
        return plan
    # Strong exact/lexical topic matches already have the normal expansions.
    query_tokens=words(plan['expanded_query'])
    if any(m['Type']=='RESEARCH_FIELD' and (m['Exact'] or
            (m['Method']=='Academic field / word match' and query_tokens and
             all(any(_same_word(t,w) for w in words(m['Entity'])) for t in query_tokens)))
            for m in existing):
        return plan
    try:
        evidence=catalogue_topic_evidence(plan['expanded_query'],document_type,min(4,top_k),
                                           include_titles=entity_type is None)
        # Literal catalogue evidence can disambiguate misleading fuzzy field
        # matches (e.g. phycology versus psychology). Keep alternatives, but
        # rank unsupported weak expansions below the catalogue evidence.
        if any(m['Method'].startswith('Specialised journal-title evidence') for m in evidence):
            supported={norm(m['Entity']) for m in evidence if m['Type']=='RESEARCH_FIELD'}
            existing=[dict(m, Score=min(m['Score'],.64))
                      if not m['Exact'] and m['Type']=='RESEARCH_FIELD'
                      and norm(m['Entity']) not in supported
                      and (m['Method'].startswith('Co-classified') or m['Method'] in
                           ('Academic field / word match','Spelling correction'))
                      else m for m in existing]
        # Preserve all old candidates. Reinforce existing weak matches or add new
        # real indexed classifications, rather than discarding prior results.
        by_key={(norm(m['Entity']),m['Type']):m for m in existing}
        for m in evidence:
            key=(norm(m['Entity']),m['Type'])
            old=by_key.get(key)
            if old is None or (not old['Exact'] and m['Score']>old['Score']):
                by_key[key]=m
        plan['matches']=sorted(by_key.values(),key=lambda m:(not m['Exact'],
                    -m['Score'],norm(m['Entity']),m['Type']))
    except Exception as exc:
        # The existing search remains usable even if the supplementary lookup fails.
        print('Catalogue topic expansion unavailable:',repr(exc))
    return plan


# Backwards-compatible helper for previous UI versions.
def suggest_entities(query, entity_type=None, document_type=None, top_k=5):
    return [m for m in build_search_plan(query,entity_type,document_type,top_k)['matches'] if not m['Exact']][:top_k]


def is_topic_query(query):
    alias = ALIASES.get(norm(query))
    if alias and alias[1]=='RESEARCH_FIELD':
        return True
    return any(lexical_field_score(query,n)>0 for n,_ in get_candidate_entities('RESEARCH_FIELD'))
